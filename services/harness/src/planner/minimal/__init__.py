"""The minimal planner: a short instruction, three tools and a compact brief.

The model writes a draft program (`planner.draft.Draft`) through one `plan` tool.
The server lowers it (`planner.draft.lower`), admits, translates and compiles it on
every call, and answers every problem at once. `ask_user` and `get_skill` are the
declarations `harness.shared_tools` states for every harness agent.

- `instruction`: the system instruction.
- `declaration`: the three tool declarations.
- `brief`: the first message, rendered from the planner entry's session state.
- `agent`: the run, with no agent framework (`run_minimal_planner`).
"""
