"""When a completed run's result counts as delivered: once a hand-back listing its frames is in the
turn's cursor and every frame was read, or refused `do_not_retry`, which a later turn would meet
again.

Any other run is recorded `Undelivered` before its hand-back is written, and the next turn lists it
again until `MAX_DELIVERY_ATTEMPTS` or `MAX_PENDING_AGE` ends it.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from harness.pipeline.execution.ledger import (
    Delivered,
    LedgerUnavailableError,
    RunLedger,
    Undelivered,
    record_change,
)

logger = logging.getLogger(__name__)

RESULT_UNDELIVERED = "result_undelivered"


@dataclass(frozen=True)
class Delivery:
    """`standing` has the fields the run's standing gains. Call `acknowledge` once the turn's cursor
    has the hand-back.
    """

    standing: dict[str, str]
    acknowledge: Callable[[], Awaitable[None]]


def frame_read(view: Mapping[str, Any]) -> bool:
    """Whether a `describe_frame` answer counts as read: described, or refused `do_not_retry`."""
    if view.get("outcome") == "ok":
        return True
    return (view.get("refusal") or {}).get("retry_mode") == "do_not_retry"


async def deliver(ledger: RunLedger, run_id: str, *, read: bool) -> Delivery:
    """The delivery of completed run `run_id` by a hand-back whose frames were all `read` or not.

    A store fault while recording leaves the run as it stands, for the next turn to list again.
    """
    if read:

        async def acknowledge() -> None:
            try:
                await ledger.record(run_id, Delivered())
            except Exception:
                logger.warning(
                    "delivery: run %s's delivery could not be recorded; the next turn lists it "
                    "again",
                    run_id,
                    exc_info=True,
                )

        return Delivery(standing={}, acknowledge=acknowledge)
    try:
        run = await record_change(ledger, run_id, Undelivered())
    except LedgerUnavailableError:
        logger.warning(
            "delivery: run %s's undelivered result could not be recorded; the next turn lists "
            "it again",
            run_id,
            exc_info=True,
        )
        return Delivery(standing={"code": RESULT_UNDELIVERED}, acknowledge=_nothing)
    if not run.delivered:
        return Delivery(standing={"code": RESULT_UNDELIVERED}, acknowledge=_nothing)
    standing = {
        "code": RESULT_UNDELIVERED,
        "reason": "its frames could not be read, so it is not listed again",
    }
    return Delivery(standing=standing, acknowledge=_nothing)


async def _nothing() -> None:
    return None
