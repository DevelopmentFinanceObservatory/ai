"""The `PlannerModel` interface the turn graph's `planner` node drafts with."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol

from harness.plan.model.plan import DecisionPick

if TYPE_CHECKING:
    from harness.agents.host.events import GraphEvent
    from harness.plan.model.requirements import Unit
    from harness.turn.node import NodeCtx


class PlannerModel(Protocol):
    """Drafts a compiled plan from the conversation's search readings. It returns one of:

    - `{"plan": ..., "summary": ...}`, with an optional `note` the card opens with.
    - `{"refused": {"text", "final", "code"}}`. `final` says no other plan for the same ask can
      succeed. The plan on record then stays, and one still `PENDING_APPROVAL` is offered again
      unchanged.
    - `{"asked": {"call_id", "args"}}`, a question for the user, whose `answer` the next call gets.

    `pick` is an option the user picked on the card, which the plan must state. With `restart` the
    planner drops the plan it recorded for the question. `readings` are oldest first.
    """

    async def __call__(
        self,
        *,
        ctx: NodeCtx[GraphEvent],
        question: str,
        readings: Sequence[Mapping[str, Any]],
        prior_plan: dict[str, Any] | None = None,
        refusal: dict[str, Any] | None = None,
        amendment: str | None = None,
        canvas_digest: dict[str, Any] | None = None,
        conversation_digest: dict[str, Any] | None = None,
        pick: DecisionPick | None = None,
        answer: dict[str, Any] | None = None,
        restart: bool = False,
    ) -> dict[str, Any]: ...

    async def revise(
        self,
        *,
        ctx: NodeCtx[GraphEvent],
        prior_plan: dict[str, Any],
        evidence_requirements: Sequence[Mapping[str, Any]],
        inherits: Mapping[str, str],
        picked: Collection[str] = (),
        units: Mapping[str, Unit] | None = None,
    ) -> dict[str, Any]:
        """Amend `prior_plan` with `evidence_requirements` and compile it again, calling no model.
        Returns what `__call__` does.

        `inherits` maps each new spec_id to the one it replaces. `picked` has the spec_ids the user
        picked, whose measure decision is then theirs, and `units` the whole unit picked, by the
        row's slot. A refusal may leave the planner's drafting state changed, which the caller
        restores.
        """
        ...
