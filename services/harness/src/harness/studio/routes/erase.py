"""The `POST /api/studio/erase` route: erase conversations nobody owns any more."""

from __future__ import annotations

import logging
from types import FunctionType

from fastapi import Header

from harness.settings import Settings
from harness.studio.auth import principal_for
from harness.studio.runner import StudioRunner
from harness.turn.conversation.store.erase import Erasure
from harness.wire.requests import EraseRequest, EraseResult

logger = logging.getLogger("harness.studio")


def build_erase(studio: StudioRunner, *, settings: Settings) -> FunctionType:
    """The `POST /api/studio/erase` handler, bound to `studio` and `settings`."""

    async def erase(
        body: EraseRequest, authorization: str | None = Header(default=None)
    ) -> EraseResult:
        """Erase each conversation `body` names, each in its own transaction, so a request
        that fails part way is sent again whole."""
        principal = principal_for(authorization, settings=settings)
        found: dict[Erasure, list[str]] = {outcome: [] for outcome in Erasure}
        for conversation_id in dict.fromkeys(body.conversation_ids):
            outcome = await studio.store.erase(principal, conversation_id, dry_run=body.dry_run)
            found[outcome].append(conversation_id)
        logger.info(
            "studio erase: %d erased, %d absent, %d busy, dry_run=%s",
            *(len(found[outcome]) for outcome in Erasure),
            body.dry_run,
        )
        return EraseResult(
            dry_run=body.dry_run,
            erased=found[Erasure.ERASED],
            absent=found[Erasure.ABSENT],
            busy=found[Erasure.BUSY],
        )

    return erase
