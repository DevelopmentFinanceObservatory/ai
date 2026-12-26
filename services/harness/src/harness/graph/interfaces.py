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
    """Drafts (or redrafts) a compiled plan from the conversation's search readings.

    Returns
    `{"plan": <harness.plan.model.plan.Plan as JSON>, "summary": <approval summary>}` on a draft, or
    `{"refused": {"text": <plain sentence>, "final": <bool>, "code": <refusal code>}}` when the
    planner ends the entry without one (`harness.agents.host.adapter.PlannerAdapter._refused`).
    `final` says no other plan for the same ask can succeed, and `code` names the refusal for a
    caller that tells refusals apart; a planner that made no plan also names, under
    `last_refusal`, the code its last draft was refused on, and says, under
    `asks_planned`, what each ask came to (`harness.agents.host.answers.asks_said`). It returns
    `{"asked": {"call_id", "args"}}` when the planner's run ended on a question for the user, which
    the node pauses on; the resume calls the planner again with the user's `answer` to it. A
    draft whose card opens with a sentence of the planner's own carries it under `note`. The node
    validates a drafted plan itself, so a malformed one fails here rather than at the
    approve gate. A refusal never writes `ctx.state["plan"]`, so whatever plan
    was already there is what this call leaves behind. Where that record is a
    plan still `PENDING_APPROVAL` (an amendment that hit the cap trying to
    redraft it), the node routes back to `approve`, offering that same,
    unmodified plan again. Only a refusal with nothing `PENDING_APPROVAL` on
    record (the cap hit on a first draft, or on a replan against an
    already-approved plan) goes to `plan_done`, which hands the refusal back to
    the orchestrator.

    `prior_plan` is the record the graph holds, which the planner seeds its
    own session from before drafting. `refusal` and `amendment` are set on the
    replan and amend re-entries. `pick` is set on the amend re-entry a switch
    of a planner decision on the plan card opens: the option the user picked,
    which the drafted plan has to state. A refused pick entry's `refused` also
    carries `reason`, one sentence for the user, as `revise`'s does. `restart`
    is set on the entry that drafts the question again from the start because
    the plan on record could not be read or rests on a stale whole
    (`harness.graph.nodes.planning`). The planner drops whatever plan it
    recorded for the question before drafting, `amendment` or no.

    `ctx` is the planner node's own `NodeCtx`: a planner that runs a model
    reads and writes the turn's state through it, appends its run's records
    to the turn's transcript and emits its run's events
    (`harness.agents.host.adapter.PlannerAdapter`). A planner with no model run
    reads only its state.

    `readings` are the search readings of the conversation's earlier turns
    (`ORCHESTRATOR_PRIOR_LEDGER_KEY`) and then this turn's
    (`ORCHESTRATOR_SEARCHES_KEY`), oldest first, which the adapter shows its
    planner.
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

        The graph's `switch` node revises the plan this way once a switched
        scope choice has its own spec_id: each requirement re-pinned to it is
        restated, and every decision the pins state follows its pin.
        `inherits` maps each new spec_id to the one it replaces. `picked`
        holds the spec_ids the user picked by the switch, such as another
        count on a count row, whose measure decision is then theirs, and
        `units` the whole unit a switch of a unit row picked, by the row's
        slot (`harness.pipeline.prices.unit_slot`), which admission holds the
        row's requirements to. Answers as `__call__` does: the revised plan,
        `PENDING_APPROVAL`, with its summary, or a refusal. A refusal may
        leave the planner's own drafting state changed, which the caller
        restores.
        """
        ...
