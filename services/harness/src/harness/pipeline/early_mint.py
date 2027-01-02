"""Early mints: each retrieval of an offered plan card sent in the background while the user reads
the card, so dfo-apis has the version, or is building it, when the approved run asks for it.

The arguments have to be the ones the run sends, or the run asks for another version. dfo-apis runs
a started job whether or not the card is approved. Nothing here touches the card, the plan or the
run ledger, and a failure is logged and dropped.

The ai service's CPU is throttled once a request ends, so the response that offered the card waits
for its calls before it closes (`settle`), after the turn's lock is released.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from common.service.lifecycle import LIFECYCLE

from harness.pipeline.surface.context import current_conversation_id
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.terms.workflow import ToolId

logger = logging.getLogger(__name__)

# Nothing in this process observes a conversation ending, so the record is a bounded LRU.
MAX_CONVERSATIONS = 256

GET_DATA = ToolId(server="data-mcp", name="get_data")

SendGetData = Callable[[dict[str, Any]], Awaitable[str]]


@dataclass(kw_only=True)
class _Call:
    spec_id: Any
    offered_at: float
    sent: bool = False
    logged: bool = False


@dataclass(kw_only=True)
class _MintSet:
    """One card's early calls. `settled` are those a `settle` has already waited for."""

    revision: str
    slots: asyncio.Semaphore
    calls: dict[asyncio.Task[None], _Call] = field(default_factory=dict)
    awaited: set[asyncio.Task[None]] = field(default_factory=set)


class EarlyMints:
    """Starts each offered card's retrievals before the user approves it.

    At most `max_concurrent` of one card's calls are in flight at once. `settle` waits `settle_s` at
    most.
    """

    def __init__(
        self,
        *,
        send: SendGetData,
        max_concurrent: int,
        settle_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._send = send
        self._max_concurrent = max_concurrent
        self._settle_s = settle_s
        self._clock = clock
        # Least recently offered first.
        self._sets: OrderedDict[str, _MintSet] = OrderedDict()
        # Every call not yet finished, so none is collected mid-flight and `aclose` can cancel them.
        self._tasks: set[asyncio.Task[None]] = set()

    def offer(self, plan: Plan) -> None:
        """Start `plan`'s retrievals, unless this conversation last started the same revision.
        Returns at once.

        The calls run in the current context, so they name the conversation's caller. Once the
        process lifecycle's gate has shut, an offer is logged and starts nothing.
        """
        if not LIFECYCLE.admitting:
            logger.warning("early mint: an offer after shutdown started nothing")
            return
        if plan.workflow is None:
            return
        revision = plan_revision(plan)
        conversation = current_conversation_id.get()
        latest = self._sets.get(conversation)
        if latest is not None:
            if latest.revision == revision:
                return
            self._withdraw(latest)
        mint_set = _MintSet(revision=revision, slots=asyncio.Semaphore(self._max_concurrent))
        self._sets[conversation] = mint_set
        self._sets.move_to_end(conversation)
        while len(self._sets) > MAX_CONVERSATIONS:
            _, evicted = self._sets.popitem(last=False)
            self._withdraw(evicted)
        for step in plan.workflow.steps:
            if step.tool != GET_DATA or step.bindings:
                continue
            args = dict(step.args)
            call = _Call(spec_id=args.get("spec_id"), offered_at=self._clock())
            task = asyncio.create_task(self._mint(mint_set, call, args))
            mint_set.calls[task] = call
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    def withdraw(self) -> None:
        """Withdraw the latest card's calls still waiting for a slot, once the card is approved."""
        mint_set = self._sets.get(current_conversation_id.get())
        if mint_set is not None:
            self._withdraw(mint_set)

    def _withdraw(self, mint_set: _MintSet) -> None:
        for task, call in mint_set.calls.items():
            if not (call.sent or task.done()):
                task.cancel()
                self._log(mint_set, call, "withdrawn")

    async def settle(self) -> bool:
        """Wait, `settle_s` at most, for the latest card's calls no earlier `settle` waited for, and
        return whether it waited. Calls still pending are left running.

        Each call is waited for once, by the stream that offered it, so a later stream, such as the
        approval's, never waits on it.
        """
        mint_set = self._sets.get(current_conversation_id.get())
        if mint_set is None:
            return False
        pending = [
            task for task in mint_set.calls if not task.done() and task not in mint_set.awaited
        ]
        if not pending:
            return False
        mint_set.awaited.update(pending)
        _, unsent = await asyncio.wait(pending, timeout=self._settle_s)
        for task in unsent:
            self._log(mint_set, mint_set.calls[task], "unsent_at_stream_end")
        return True

    async def _mint(self, mint_set: _MintSet, call: _Call, args: dict[str, Any]) -> None:
        async with mint_set.slots:
            call.sent = True
            try:
                outcome = await self._send(args)
            except Exception as exc:
                outcome = f"error:{type(exc).__name__}"
        if not call.logged:
            self._log(mint_set, call, outcome)

    def _log(self, mint_set: _MintSet, call: _Call, outcome: str) -> None:
        call.logged = True
        logger.info(
            "early mint: spec_id=%s plan_revision=%s outcome=%s elapsed_s=%.2f",
            call.spec_id,
            mint_set.revision,
            outcome,
            self._clock() - call.offered_at,
        )

    async def aclose(self) -> None:
        """Cancel every call still running and wait for them to unwind until the shutdown's
        deadline. Call it once the lifecycle's gate has shut, which refuses later offers.
        """
        tasks = [task for task in self._tasks if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            left_s = LIFECYCLE.deadline() - asyncio.get_running_loop().time()
            _, unwinding = await asyncio.wait(tasks, timeout=max(left_s, 0))
            if unwinding:
                logger.warning(
                    "early mint: %d call(s) still unwinding at the shutdown deadline",
                    len(unwinding),
                )
        self._sets.clear()
