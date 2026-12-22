"""How apis admits a `get_data` call's mint: at once, or only when it has room.

A `get_data` call from the harness whose request `_meta` carries
`MINT_ADMISSION_META_KEY` set to `BACKGROUND_ADMISSION` or `BACKGROUND_LOAD`
mints in the background (`requested_admission`): its mint POST carries
`MINT_ADMISSION_HEADER: background`, and apis admits it only while it holds
spare work capacity. Otherwise it answers 503 `service_unavailable` with
`constraint_id` `BACKGROUND_DECLINED`, which this service's refusal carries
on to the caller in its `fix` (`declined_in_background`). The call's tool-call
span carries `BACKGROUND_MINT_SPAN_ATTRIBUTE`. The two values differ in what the
call waits for.

A `BACKGROUND_ADMISSION` call starts the mint and leaves it. It answers once its
POST has been written out (`background_result`, outcome `"posted"`), or with apis'
answer when that comes first, or at once with outcome `"joined"` when a POST of the
same request is already open (`data_mcp.get_data.mint._post_mint`). The POST itself
stays open in a task of its own until apis answers, since apis runs the mint on CPU
that Cloud Run allocates only while the request is open. The call never polls and
reads no frame. The harness sends it for a card's mints before the user approves
the card (`harness.pipeline.early_mint`).

A `BACKGROUND_LOAD` call waits for the frame. Past the admission header it runs as
a foreground call does: it joins an open POST of the same request, polls a queued
operation with progress reports, reads the frame and answers with the digest. Its
POST closes when the call is cancelled, unless another call waits on it.

A `BACKGROUND_LOAD` call also sends the header on every other dfo-apis request it
makes (`load_request_headers`, which `UpstreamClient.request` and `stream_link`
add), since its frame may never be used and apis labels each delivery line by the
header. Only the mint door acts on it. The header follows the call that sends a
request: a call joining a load's open POST makes its own polls and reads without
it, a load joining a foreground POST leaves that POST as it is, and the series
statistics fetch several calls share (`common.service.caller.shared_work_context`)
carries none.

apis can decline a background mint, and a `BACKGROUND_ADMISSION` call leaves its
POST open in a task that outlives the request, so only the harness may ask for
either: a call the harness makes in process (`common.service.supplied_call`), which
carries its `_meta` beside the call. Every other call that carries the marker,
an outside client's included, mints in the foreground, holding its connection
for the mint as any call does.

The marker rides `_meta`, outside the tool's arguments, so no input schema,
tool description or capability pin carries it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any, Final, Literal

from common.mcp.meta_keys import MINT_ADMISSION_META_KEY
from common.mcp.refusal import refusal_code
from common.service.supplied_call import in_process_call
from common.telemetry.mcp_middleware import call_meta
from fastmcp.tools import ToolResult

from data_mcp.refusals.refusal import ToolRefusal
from data_mcp.upstream.errors import UpstreamError

# The two values of `MINT_ADMISSION_META_KEY` that change anything: a mint started and
# left, and one whose call waits for its frame.
BACKGROUND_ADMISSION: Final = "background"
BACKGROUND_LOAD: Final = "background_load"

# The header apis reads a mint POST's admission from, and its one value.
MINT_ADMISSION_HEADER = "X-DFO-Mint-Admission"
_BACKGROUND_HEADER_VALUE = "background"

# The `constraint_id` apis declines a background mint under, and the key a
# refusal's `fix` carries it on under.
BACKGROUND_DECLINED = "mint_background_declined"
CONSTRAINT_ID_KEY = "constraint_id"

# The structured-content key a `BACKGROUND_ADMISSION` call's result states its outcome
# under: "minted" (apis answered 200), "queued" (202), "posted" (written out,
# with apis' answer still to come) or "joined" (not sent, since a POST of the
# same request was already open).
BACKGROUND_OUTCOME_KEY = "background_mint"

# The span attribute a background call's tool-call span carries.
BACKGROUND_MINT_SPAN_ATTRIBUTE = "dfo.background_mint"

# A mint's admission: `BACKGROUND_ADMISSION`, `BACKGROUND_LOAD`, or `None` for a
# foreground mint.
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


def admission_headers(admission: Admission) -> dict[str, str]:
    """The headers a mint POST sends for `admission`: none for a foreground mint."""
    return {} if admission is None else {MINT_ADMISSION_HEADER: _BACKGROUND_HEADER_VALUE}


def load_request_headers() -> dict[str, str]:
    """The headers every dfo-apis request of the current call sends for its
    admission: a `BACKGROUND_LOAD` call's (`requested_admission`), none for any
    other. A `BACKGROUND_ADMISSION` call marks its mint POST alone."""
    admission = requested_admission()
    return admission_headers(admission) if admission == BACKGROUND_LOAD else {}


def declined_in_background(refusal: ToolRefusal, exc: UpstreamError) -> ToolRefusal:
    """`refusal`, made from `exc`, with `exc`'s `constraint_id` added to its
    `fix` when apis declined a background mint; unchanged otherwise."""
    if exc.extensions.get(CONSTRAINT_ID_KEY) != BACKGROUND_DECLINED:
        return refusal
    return dataclasses.replace(refusal, fix={**refusal.fix, CONSTRAINT_ID_KEY: BACKGROUND_DECLINED})


def background_result(
    *, spec_id: str, outcome: Literal["minted", "queued", "posted", "joined"]
) -> ToolResult:
    """A `BACKGROUND_ADMISSION` call's answer once its mint POST has been written out, or
    answered, or at once when an open POST of the same request mints it."""
    return ToolResult(
        content=f"Background mint of {spec_id}: {outcome}.",
        structured_content={"spec_id": spec_id, BACKGROUND_OUTCOME_KEY: outcome},
    )


def background_outcome(structured: Mapping[str, Any] | None) -> str:
    """A background call's answer as one word, from its structured content:
    its `BACKGROUND_OUTCOME_KEY` (`"minted"`, `"queued"`, `"posted"` or `"joined"`),
    `"declined"` when apis had no room for it, the refusal's code otherwise, or
    `"answered"` for an answer that is none of these, a `BACKGROUND_LOAD` call's digest
    among them."""
    body = structured or {}
    if outcome := body.get(BACKGROUND_OUTCOME_KEY):
        return str(outcome)
    fix = body.get("fix")
    if isinstance(fix, Mapping) and fix.get(CONSTRAINT_ID_KEY) == BACKGROUND_DECLINED:
        return "declined"
    return refusal_code(body) or "answered"
