"""The DFO harness's turn graph.

The graph is the deterministic spine around the orchestrator agent:
routing, approval, retries and execution are code; only the orchestrator and
the planner (`PlannerModel`, implemented by `harness.agents.host.adapter`)
generate. Its nodes run on the turn loop (`harness.turn`) and its edges are
`harness.graph.workflow.EDGES`: `seed` (the runs an earlier turn left
unfinished, carried on, and any datasets the user brought from Search) ->
`orchestrate` (the agent and its tools, `harness.tools`), whose edge is the
one action the agent asked for: `ask` puts its question to the user, and
`plan` hands its brief through `plan_start` to `planner` -> `approve` ->
`execute`, whose result `plan_done` hands back to the agent. A plan-card
amendment the planner reads as a different question ends the turn at
`planner`, handing the words back for the client to send as the next turn.

Everything external is injected (`executor`, `tool_surface`,
`definition_surface`, `run_ledger`, `publisher`). The injected dependencies
are async: the real implementations (`harness.studio.clients`) call the child
MCP servers in process on the turn's own event loop, which a sync dependency
would block.

Guarantees the topology encodes:

* Approval is a pause of the `approve` node. Nothing downstream of
  `approve` exists on a path that skips it, and approval is version-bound:
  a plan amended since the reviewed version waits for a fresh approval.
* The `execute` node runs the approved plan's compiled workflow through
  `harness.pipeline.execution.entry.execute_approved_plan`, which owns
  per-step retry, the per-capability transport policy, and the
  `harness.pipeline.execution.classify.classify_refusal` policy; the node
  itself only maps what comes back onto two edges. A refusal that carries a
  choice, for the user or for a fresh discovery, routes back to the planner
  with the diagnosis attached, so choosing the correction is a plan decision
  that goes back through the approval gate. The executor makes no retry of
  its own for it. A refusal `classify_refusal` calls `STOP` is a dead end no
  replan reaches: the executor may not correct the call itself, and the user
  cannot pick a narrower one from offered candidates, so `execute` closes the
  plan at once with the refusal's own remedy instead of spending a replan on
  the identical failing call.
* Every run is admitted to the run ledger before its first dispatch, and an
  accepted run is handed back as computed only once each derived result is
  published with its replay recipe; otherwise `plan_done` hands back the
  run's ID as `pending` or `failed` and no figure.
* Execution-triggered replanning is bounded: after `MAX_REPLANS` rounds the
  plan closes with what ran, naming the step that could not.

The `approve` node's pause is the one approval gate. The planner's
`propose_plan` declares a compiled plan ready for the user's answer
(`harness.agents.planner.tools.declare_ready`) and gates nothing itself. Only
the graph's `execute` node, reached downstream of `approve`, runs a step
against a real server.
"""
