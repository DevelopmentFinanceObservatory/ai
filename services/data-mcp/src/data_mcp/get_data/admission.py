"""Which `get_data` calls the harness sends in the background, and how they answer.

A `get_data` call from the harness whose request `_meta` carries
`MINT_ADMISSION_META_KEY` set to `BACKGROUND_ADMISSION` asks dfo-apis to build the
dataset's latest version ahead of the run (`requested_admission`): it sends the version
request with `Prefer: wait=0` and answers at once
(`data_mcp.get_data.version_path.request_in_background`), outcome `"minted"` when
dfo-apis stores the version and `"queued"` when a job builds it (`background_result`).
dfo-apis runs the job whether or not anyone waits on it, so the run's own call later
reads the version the job built. A background call reads no file and registers no
frame. Its tool-call span carries `BACKGROUND_MINT_SPAN_ATTRIBUTE`. The harness sends
it for a card's retrievals before the user approves the card
(`harness.pipeline.early_mint`).

Only the harness may ask for a background call: a call the harness makes in process
(`common.service.supplied_call`), which carries its `_meta` beside the call. Every other
call that carries the marker reads in the foreground.

The marker rides `_meta`, outside the tool's arguments, so no input schema,
tool description or capability pin carries it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, Literal

from common.mcp.meta_keys import MINT_ADMISSION_META_KEY
from common.mcp.refusal import refusal_code
from common.service.supplied_call import in_process_call
from common.telemetry.mcp_middleware import call_meta
from fastmcp.tools import ToolResult

# The one value of `MINT_ADMISSION_META_KEY` that changes anything.
BACKGROUND_ADMISSION: Final = "background"

# The structured-content key a background call's result states its outcome
# under: "minted" (dfo-apis stores the version) or "queued" (a job builds it).
BACKGROUND_OUTCOME_KEY = "background_mint"

# The span attribute a background call's tool-call span carries.
BACKGROUND_MINT_SPAN_ATTRIBUTE = "dfo.background_mint"

# A call's admission: `"background"`, or `None` for a foreground call.
type Admission = Literal["background"] | None


def requested_admission() -> Admission:
    """`"background"` when the current call's `_meta` (`common.telemetry.mcp_middleware.call_meta`)
    asks for a background call and the harness sent it, in process
    (`common.service.supplied_call.in_process_call`). `None` for any other value, no
    value, or a call over HTTP."""
    if not in_process_call():
        return None
    meta = call_meta()
    if not meta or meta.get(MINT_ADMISSION_META_KEY) != BACKGROUND_ADMISSION:
        return None
    return BACKGROUND_ADMISSION


def background_result(*, spec_id: str, outcome: Literal["minted", "queued"]) -> ToolResult:
    """A background call's answer once dfo-apis has answered its version request."""
    return ToolResult(
        content=f"Background version request for {spec_id}: {outcome}.",
        structured_content={"spec_id": spec_id, BACKGROUND_OUTCOME_KEY: outcome},
    )


def background_outcome(structured: Mapping[str, Any] | None) -> str:
    """A background call's answer as one word, from its structured content: its
    `BACKGROUND_OUTCOME_KEY` (`"minted"` or `"queued"`), the refusal's code otherwise,
    or `"answered"` for an answer that is none of these."""
    body = structured or {}
    if outcome := body.get(BACKGROUND_OUTCOME_KEY):
        return str(outcome)
    return refusal_code(body) or "answered"
