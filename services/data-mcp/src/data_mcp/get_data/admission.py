"""Which `get_data` calls the harness starts ahead of a run or a model, and how they answer.

Only a call the harness makes in process may ask for it. Any other call with the marker reads in the
foreground. The marker is in `_meta`, outside the tool's arguments, so no input schema, tool
description or capability pin has it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, Literal

from common.mcp.meta_keys import MINT_ADMISSION_META_KEY
from common.mcp.refusal import refusal_code
from common.service.supplied_call import in_process_call
from common.telemetry.mcp_middleware import call_meta
from fastmcp.tools import ToolResult

# `BACKGROUND_ADMISSION` starts a build and answers at once, for a card the user has not approved
# yet. `BACKGROUND_LOAD` reads the frame of a stored version and refuses
# `operation_still_processing` where a build is needed.
BACKGROUND_ADMISSION: Final = "background"
BACKGROUND_LOAD: Final = "background_load"

# "minted" when dfo-apis stores the version, or "queued" when a job builds it.
BACKGROUND_OUTCOME_KEY = "background_mint"

BACKGROUND_MINT_SPAN_ATTRIBUTE = "dfo.background_mint"

type Admission = Literal["background", "background_load"] | None


def requested_admission() -> Admission:
    """`None` for a call over HTTP, whatever its `_meta` says."""
    if not in_process_call():
        return None
    asked = (call_meta() or {}).get(MINT_ADMISSION_META_KEY)
    return asked if asked in (BACKGROUND_ADMISSION, BACKGROUND_LOAD) else None


def background_result(*, spec_id: str, outcome: Literal["minted", "queued"]) -> ToolResult:
    return ToolResult(
        content=f"Background version request for {spec_id}: {outcome}.",
        structured_content={"spec_id": spec_id, BACKGROUND_OUTCOME_KEY: outcome},
    )


def background_outcome(structured: Mapping[str, Any] | None) -> str:
    """The outcome, a refusal's code, or `"answered"` for anything else, such as a `BACKGROUND_LOAD`
    digest.
    """
    body = structured or {}
    if outcome := body.get(BACKGROUND_OUTCOME_KEY):
        return str(outcome)
    return refusal_code(body) or "answered"
