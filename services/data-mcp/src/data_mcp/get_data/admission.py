"""Which `get_data` calls the harness starts ahead of a run or a model, and how they answer.

A `get_data` call from the harness whose request `_meta` carries
`MINT_ADMISSION_META_KEY` set to `BACKGROUND_ADMISSION` or `BACKGROUND_LOAD` is a
background call (`requested_admission`). Its tool-call span carries
`BACKGROUND_MINT_SPAN_ATTRIBUTE`. The two values differ in what the call waits for.

A `BACKGROUND_ADMISSION` call asks dfo-apis to build the dataset's latest version ahead of
the run: it sends the version request of a build nobody waits for
(`common.apis.versions.start_version`) and answers at once
(`data_mcp.get_data.version_path.request_in_background`), outcome `"minted"` when
dfo-apis stores the version and `"queued"` when a job builds it (`background_result`).
dfo-apis runs the job whether or not anyone waits on it, so the run's own call later
reads the version the job built. The call reads no file and registers no frame. The
harness sends it for a card's retrievals before the user approves the card
(`harness.pipeline.early_mint`).

A `BACKGROUND_LOAD` call reads the frame of a version dfo-apis stores, as a foreground
call does, and answers with the digest. It waits for no build: its version request
is the same one, at background priority for an account, and where a job builds the
version the call refuses `operation_still_processing` at once
(`data_mcp.get_data.version_path.read_stored_version`). The harness sends it for a
dataset a search settled before the model asks for it
(`harness.studio.clients.early_load`), and the model's own call then joins that job.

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

# The two values of `MINT_ADMISSION_META_KEY` that change anything: a build started and
# left, and a read of the frame that waits for no build.
BACKGROUND_ADMISSION: Final = "background"
BACKGROUND_LOAD: Final = "background_load"

# The structured-content key a `BACKGROUND_ADMISSION` call's result states its outcome
# under: "minted" (dfo-apis stores the version) or "queued" (a job builds it).
BACKGROUND_OUTCOME_KEY = "background_mint"

# The span attribute a background call's tool-call span carries.
BACKGROUND_MINT_SPAN_ATTRIBUTE = "dfo.background_mint"

# A call's admission: `BACKGROUND_ADMISSION`, `BACKGROUND_LOAD`, or `None` for a
# foreground call.
type Admission = Literal["background", "background_load"] | None


def requested_admission() -> Admission:
    """The background admission the current call's `_meta`
    (`common.telemetry.mcp_middleware.call_meta`) asks for, when the harness sent the
    call in process (`common.service.supplied_call.in_process_call`). `None` for any
    other value, no value, or a call over HTTP."""
    if not in_process_call():
        return None
    asked = (call_meta() or {}).get(MINT_ADMISSION_META_KEY)
    return asked if asked in (BACKGROUND_ADMISSION, BACKGROUND_LOAD) else None


def background_result(*, spec_id: str, outcome: Literal["minted", "queued"]) -> ToolResult:
    """A `BACKGROUND_ADMISSION` call's answer once dfo-apis has answered its version
    request."""
    return ToolResult(
        content=f"Background version request for {spec_id}: {outcome}.",
        structured_content={"spec_id": spec_id, BACKGROUND_OUTCOME_KEY: outcome},
    )


def background_outcome(structured: Mapping[str, Any] | None) -> str:
    """A background call's answer as one word, from its structured content: its
    `BACKGROUND_OUTCOME_KEY` (`"minted"` or `"queued"`), the refusal's code otherwise,
    or `"answered"` for an answer that is none of these, a `BACKGROUND_LOAD` call's
    digest among them."""
    body = structured or {}
    if outcome := body.get(BACKGROUND_OUTCOME_KEY):
        return str(outcome)
    return refusal_code(body) or "answered"
