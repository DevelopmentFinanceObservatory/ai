"""The DFO harness's turn graph. Routing, approval, retries and execution are code.

- No path to `execute` skips the pause of the `approve` node, and a plan amended since the reviewed
  version waits for a fresh approval.
- A refusal that offers a choice goes back to the planner, so the correction passes the approval
  gate again.
- A run is admitted to the ledger before its first dispatch, and its figures are handed back only
  once each derived result is published.

Injected dependencies are async, since a sync one would block the turn's event loop.
"""
