"""Env-driven settings for the planner agent."""

from __future__ import annotations

from common.service.settings import BaseServiceSettings
from google.genai import types
from pydantic import ValidationInfo, field_validator

from harness.settings import ThinkingLevelName, normalise_thinking_level

# Pinned to a concrete version so an eval score is attributable to one model: under a floating
# alias, a score that moves could mean a changed instruction or a repointed alias. It must name the
# same model as `harness.settings.Settings.model_name`, since Studio refuses any other.
_PINNED_AGENT_MODEL = "gemini-helium"

DEFAULT_PLANNER_THINKING_LEVEL: ThinkingLevelName = "LOW"


class AgentSettings(BaseServiceSettings):
    """The model the planner agent runs on.

    Separate from `harness.settings.Settings`, which configures the service
    around it (the MCP URLs, the session backend) and whose `model_name`
    drives the orchestrator. A caller reads a model string from here without
    that surface, so the eval agents under `evals/` read the same field the
    service does.

    `PLANNER_MODEL_NAME` overrides the pin, which is how a different model is
    scored (see `evals/README.md`).
    `PLANNER_THINKING_LEVEL` sets the planner's reasoning effort, read
    case-insensitively; unset or blank means `DEFAULT_PLANNER_THINKING_LEVEL`.
    """

    planner_model_name: str = _PINNED_AGENT_MODEL
    planner_thinking_level: ThinkingLevelName = DEFAULT_PLANNER_THINKING_LEVEL

    @field_validator("planner_thinking_level", mode="before")
    @classmethod
    def _normalise_thinking_level(cls, value: object, info: ValidationInfo) -> object:
        return normalise_thinking_level(cls, value, info)


# Unset, `gemini-3.8-flash` reasons at a much larger default. `LOW` gives the same validity on the
# planner's brief at a fraction of the wall time. `MINIMAL` is a flash-lite-only value it rejects.
# `include_thoughts=True` shows in a trace what a generation reasoned; `without_unsigned_thoughts`
# keeps that out of later requests and the transcript.
def agent_thinking_config(level: ThinkingLevelName) -> types.ThinkingConfig:
    return types.ThinkingConfig(thinking_level=types.ThinkingLevel(level), include_thoughts=True)
