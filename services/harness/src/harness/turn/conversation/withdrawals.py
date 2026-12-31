"""What a conversation learns of the withdrawals of the dataset versions it stands on.

A follow-up asks dfo-apis for each version an earlier turn read or drew
(`harness.turn.conversation.store.store.StudioStore.cited_versions`) before it opens. The turns
from the first that used a withdrawn version up to the one that learnt of it may state its
figures, so no model reads their answers, nor a card drawn from it
(`ConversationState.withdrawn`). The stored records keep them. A turn paused before the
withdrawal and answered after it keeps what it opened on; the next turn leaves its answer out.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Container, Sequence
from typing import NamedTuple

from common.apis.auth import ApisAuthError, apis_auth_provider
from common.apis.client import LiveApisClient
from common.apis.errors import LiveApisError

logger = logging.getLogger(__name__)

# What a model reads in place of an answer, and of a card's title and figures.
ANSWER_WITHHELD = (
    "[This answer is left out: data it used was withdrawn. Fetch the current data to answer again.]"
)
CARD_WITHHELD = "[left out: the data behind this card was withdrawn]"
CHANGE_WITHHELD = "Change a card whose data was withdrawn since."

# How long a follow-up waits for its versions, together.
CHECK_BUDGET_S = 2.0
_CHECKS_AT_ONCE = 8
_WITHDRAWN = frozenset({"version_withdrawn", "version_replaced"})


class CitedVersion(NamedTuple):
    """A version turn `turn` read, or that card `component_id` was drawn from."""

    dataset_id: str
    content_version: str
    turn: int | None = None
    component_id: str | None = None

    @property
    def key(self) -> str:
        return f"{self.dataset_id}/{self.content_version}"


type IsWithdrawn = Callable[[str, str], Awaitable[bool]]


class ApisWithdrawals:
    """Whether dfo-apis at `base_url` withdrew a dataset version. Build it once for the
    process and close it at shutdown (`aclose`)."""

    def __init__(self, *, base_url: str, client: LiveApisClient | None = None) -> None:
        self._client = client or LiveApisClient(
            base_url=base_url,
            first_party=True,
            auth=apis_auth_provider(base_url=base_url),
            read_timeout_s=CHECK_BUDGET_S,
            max_attempts=1,
        )

    async def __call__(self, dataset_id: str, content_version: str) -> bool:
        try:
            await self._client.read_dataset_version(
                dataset_id=dataset_id, content_version=content_version
            )
        except LiveApisError as exc:
            if exc.code in _WITHDRAWN:
                return True
            # apis holds no such version, so it withdrew none.
            if exc.code == "version_unknown":
                return False
            raise
        return False

    async def aclose(self) -> None:
        await self._client.aclose()


async def withdrawn_since(
    cited: Sequence[CitedVersion],
    is_withdrawn: IsWithdrawn,
    *,
    known: Container[str],
    budget_s: float = CHECK_BUDGET_S,
) -> dict[str, list[CitedVersion]]:
    """The uses in `cited` of each withdrawn version `known` does not hold, by its key. A
    version dfo-apis does not answer for within `budget_s` is logged and left out, and the next
    follow-up asks again."""
    uses: dict[str, list[CitedVersion]] = {}
    for version in cited:
        if version.key not in known:
            uses.setdefault(version.key, []).append(version)
    gate = asyncio.Semaphore(_CHECKS_AT_ONCE)
    until = asyncio.get_running_loop().time() + budget_s

    async def check(version: CitedVersion) -> bool:
        try:
            async with asyncio.timeout_at(until), gate:
                return await is_withdrawn(version.dataset_id, version.content_version)
        except (TimeoutError, LiveApisError, ApisAuthError) as exc:
            logger.warning(
                "studio withdrawals: version %s not checked: %s code=%s",
                version.key,
                type(exc).__name__,
                getattr(exc, "code", None),
            )
            return False

    gone = await asyncio.gather(*(check(versions[0]) for versions in uses.values()))
    return {key: uses[key] for key, withdrawn in zip(uses, gone, strict=True) if withdrawn}
