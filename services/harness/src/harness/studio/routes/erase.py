"""The `POST /api/studio/erase` route: erase conversations nobody owns any more."""

from __future__ import annotations

import logging
from types import FunctionType

from fastapi import Header, HTTPException

from harness.db.adk_archive import live_adk_tables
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
        that fails part way is sent again whole. A server with no `STUDIO_API_TOKEN`
        admits any bearer, so it refuses to erase."""
        principal = principal_for(authorization, settings=settings)
        if settings.studio_api_token is None:
            raise HTTPException(status_code=403, detail="set STUDIO_API_TOKEN to erase")
        # `adk_archive restore` puts ADK's copy back under names `erase_rows` leaves alone,
        # and an import can bring the conversation back from it.
        if await live_adk_tables(studio.store.engine):
            raise HTTPException(status_code=503, detail="ADK's tables are restored")
        found: dict[Erasure, list[str]] = {outcome: [] for outcome in Erasure}
        for conversation_id in dict.fromkeys(body.conversation_ids):
            stored_under = await studio.store.stored_principal(conversation_id)
            outcome = await studio.store.erase(
                stored_under or principal, conversation_id, dry_run=body.dry_run
            )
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
