"""One log line per model call, so "token usage" in a server log shows what a turn cost."""

from __future__ import annotations

import logging

from google.genai import types

logger = logging.getLogger(__name__)


def log_usage(component: str, usage: types.GenerateContentResponseUsageMetadata | None) -> None:
    if usage is None:
        logger.info("token usage component=%s (no usage metadata reported)", component)
        return
    logger.info(
        "token usage component=%s prompt=%s cached=%s output=%s thoughts=%s total=%s",
        component,
        usage.prompt_token_count or 0,
        usage.cached_content_token_count or 0,
        usage.candidates_token_count or 0,
        usage.thoughts_token_count or 0,
        usage.total_token_count or 0,
    )


__all__ = ["log_usage"]
