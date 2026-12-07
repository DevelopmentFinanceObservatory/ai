"""The names, descriptions and parameter texts of `ask_user` and `get_skill`.

A module with no imports, so `harness.agents.orchestrator.minimal_surface` can state its
tables from these without reaching `harness.tools.shared` (the models and the
field builders). The parameter texts are keyed by dotted path as
`harness.agents.orchestrator.declarations` keys them.
"""

ASK_USER_NAME = "ask_user"
GET_SKILL_NAME = "get_skill"

ASK_USER_DESCRIPTION = (
    "Ask the user one to three questions with likely answers, and end your turn after calling it."
)
GET_SKILL_DESCRIPTION = "Load a skill a search result named, or one of its files, a page at a time."

ASK_USER_PARAM_DESCRIPTIONS: dict[str, str] = {
    "questions": "One question with the answers it offers.",
    "questions.question": "The question as the user reads it.",
    "questions.options": "Likely answers; empty for a unit question.",
    "questions.options.label": "The answer as the user reads it.",
    "questions.options.spec_id": "The candidate's spec_id, for a candidate answer.",
    "questions.unit_of": "Spec_id of the part whose unit is asked.",
    "questions.prices": "Prices a skill prefers, on a unit question.",
    "questions.multi_select": "True when several answers can hold together.",
}
GET_SKILL_PARAM_DESCRIPTIONS: dict[str, str] = {
    "skill_id": "Id of a skill a search result named.",
    "path": "A file path as the skill lists it.",
    "offset": "Page start: 0 or a closing line's offset.",
    "digest": "The digest a closing line names.",
}

# The ask tool of the planner the minimal planner replaced, the call name its
# asks are stored under in the transcripts of the conversations it served.
# `harness.agents.planner.session.session_steps` reads those asks by this name, and
# `harness.agents.planner.call` reads the stored `propose_plan` refusals whose `action.call`
# names it, so renaming the value would stop those transcripts reading.
# Admission's refusals still name it in `action.call`, whose arguments are
# this tool's. The served planner never shows its model an `action`:
# `harness.agents.planner.prompt.refusals` restates each refusal in its own words. Refusal
# messages, which reach the model on `invalid_plan`, name the tool the model
# holds, `ask_user` (`harness.plan.texts.ASK_USER_NAME`).
PLANNER_ASK = "ask_user_question"

__all__ = [
    "ASK_USER_DESCRIPTION",
    "ASK_USER_NAME",
    "ASK_USER_PARAM_DESCRIPTIONS",
    "GET_SKILL_DESCRIPTION",
    "GET_SKILL_NAME",
    "GET_SKILL_PARAM_DESCRIPTIONS",
    "PLANNER_ASK",
]
