"""The refusal of a caller whose allowance is used up, in the words every
server and the reader's own sentence share.

dfo-apis counts what each caller asks of it by the UTC day, a guest by network address
and a signed-in caller by account. `allowance_spent` words the refusal data-mcp and
analysis-mcp answer. `harness.cards.plan_card` builds the sentence a reader gets from the
same texts, by the `fix.kind` and the `fix.resets_in` stated here.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.reading.waits import wait_words
from common.service.caller import ADDRESS_CALLER, WEBSITE_CALLER, current_caller, current_end_caller

ALLOWANCE_EXHAUSTED = "allowance_exhausted"

# The allowance of builds by its name in dfo-apis' limits (`params.allowance`).
_BUILD = "build"

# The `fix.kind`, and the name in `params.allowance`, of the amount that questions in words may
# spend on models in an hour or a day.
MODEL_SPEND = "model_spend"

# The `fix.kind` of a spent allowance of builds, by whose it is.
NETWORK_BUILDS = "network_builds"
ACCOUNT_BUILDS = "account_builds"

# What is used up and when it starts again, without a closing stop, so that the time left
# can follow it.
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
    """The spent allowance that the `params` of a `/v2` problem name, `None` where they name
    none."""
    named: Any = params.get("allowance") if isinstance(params, Mapping) else None
    return named if isinstance(named, str) else None


def allowance_spent(*, allowance: str | None, wait_s: float | None) -> tuple[str, dict[str, str]]:
    """The message and `fix` of the refusal of a call whose allowance is used up.

    `fix` holds `resets_in`, the time left in words, `kind`, `MODEL_SPEND` or whose allowance
    of builds it is, and for a guest `remedy`, that signing in gives a larger one. Each is left out where
    it is not known.

    Args:
        allowance: The allowance by dfo-apis' name (`allowance_named`), `None` when it is
            not stated.
        wait_s: The seconds until the allowance starts again, when dfo-apis states them.
    """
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
