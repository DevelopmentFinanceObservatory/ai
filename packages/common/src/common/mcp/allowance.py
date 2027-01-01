"""The refusal of a caller whose allowance is used up, in the words every server shares.

`harness.cards.plan_card` builds the reader's sentence from the same texts, by `fix.kind` and
`fix.resets_in`. dfo-apis counts by the UTC day, a guest by network address and a signed-in caller
by account.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.reading.waits import wait_words
from common.service.caller import ADDRESS_CALLER, WEBSITE_CALLER, current_caller, current_end_caller

ALLOWANCE_EXHAUSTED = "allowance_exhausted"

# By its name in dfo-apis' limits (`params.allowance`).
_BUILD = "build"

# The amount that questions in words may spend on models in an hour or a day.
MODEL_SPEND = "model_spend"

# The `fix.kind` of a spent allowance of builds, by whose it is.
NETWORK_BUILDS = "network_builds"
ACCOUNT_BUILDS = "account_builds"

# No closing stop, so that the time left can follow it.
ALLOWANCE_SPENT = "Today's allowance for such requests is used up, and starts again at 00:00 UTC"
MODEL_SPEND_SPENT = (
    "The amount set for new questions in words is used up, and they can be asked again later"
)
BUILDS_SPENT: Mapping[str, str] = {
    kind: (
        f"Your {holder} has used today's allowance of new calculations and data builds, "
        "which starts again at 00:00 UTC"
    )
    for kind, holder in ((NETWORK_BUILDS, "network"), (ACCOUNT_BUILDS, "account"))
}

_SIGN_IN = "Signing in gives a larger allowance."


def allowance_named(params: object) -> str | None:
    named: Any = params.get("allowance") if isinstance(params, Mapping) else None
    return named if isinstance(named, str) else None


def allowance_spent(*, allowance: str | None, wait_s: float | None) -> tuple[str, dict[str, str]]:
    """The message and `fix` of the refusal. A member of `fix` is left out where it is not known."""
    caller = current_end_caller() or current_caller() or ""
    guest = ADDRESS_CALLER.fullmatch(caller) is not None
    fix: dict[str, str] = {}
    if allowance == MODEL_SPEND:
        fix["kind"] = MODEL_SPEND
    elif allowance == _BUILD and WEBSITE_CALLER.fullmatch(caller):
        fix["kind"] = NETWORK_BUILDS if guest else ACCOUNT_BUILDS
    if wait_s is not None:
        fix["resets_in"] = wait_words(wait_s)
    if guest:
        fix["remedy"] = _SIGN_IN

    spent = {MODEL_SPEND: MODEL_SPEND_SPENT, **BUILDS_SPENT}.get(
        fix.get("kind", ""), ALLOWANCE_SPENT
    )
    left = f", in {fix['resets_in']}" if "resets_in" in fix else ""
    remedy = f" {_SIGN_IN}" if guest else ""
    message = (
        f"{spent}{left}.{remedy} No service failed. Asking for the same thing again, by this "
        "tool or another, is refused until then: tell the user, and answer from data already "
        "fetched."
    )
    return message, fix
