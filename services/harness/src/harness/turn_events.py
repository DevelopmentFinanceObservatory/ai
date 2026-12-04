"""The name the planner's ask goes by.

Imports nothing of the harness's own, so the planner, the orchestrator, the
submission tools, the evals and the tests all import it without a cycle.
"""

from __future__ import annotations

# The ask tool of the planner the minimal planner replaced, the call name its
# asks are stored under in the transcripts of the conversations it served.
# `planner.session.session_steps` reads those asks by this name, and
# `planner.call` reads the stored `propose_plan` refusals whose `action.call`
# names it, so renaming the value would stop those transcripts reading.
# Admission's refusals still name it in `action.call`, whose arguments are
# this tool's. The served planner never shows its model an `action`:
# `planner.minimal.refusals` restates each refusal in its own words. Refusal
# messages, which reach the model on `invalid_plan`, name the tool the model
# holds, `ask_user` (`harness.shared_tool_texts.ASK_USER_NAME`).
PLANNER_ASK = "ask_user_question"
