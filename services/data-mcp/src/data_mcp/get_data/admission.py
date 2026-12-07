"""How apis admits a `get_data` call's mint: at once, or only when it has room.

A `get_data` call from the harness whose request `_meta` carries
`MINT_ADMISSION_META_KEY` set to `BACKGROUND_ADMISSION` mints in the
background (`requested_admission`): its mint POST carries
`MINT_ADMISSION_HEADER: background`, and apis admits it only while it holds
spare work capacity. Otherwise it answers 503 `service_unavailable` with
`constraint_id` `BACKGROUND_DECLINED`, which this service's refusal carries
on to the caller in its `fix` (`declined_in_background`). A background call
answers once its POST has been written out (`background_result`, outcome
`"posted"`), or with apis' answer when that comes first, or at once with
outcome `"joined"` when a POST of the same request is already open
(`data_mcp.get_data.mint._post_mint`). The POST itself stays
open in a task of its own until apis answers, since apis runs the mint on CPU
that Cloud Run allocates only while the request is open. It never polls and
reads no frame. Its tool-call span carries `BACKGROUND_MINT_SPAN_ATTRIBUTE`.
The harness sends it for a card's mints before the user approves the card
(`harness.pipeline.early_mint`).

A background call answers before its mint ends and leaves the POST open in a
task that outlives the request, so only the harness may ask for one: a call
the harness makes in process (`common.service.supplied_call`), which carries its `_meta`
beside the call. Every other call that carries the marker,
an outside client's included, mints in the foreground, holding its connection
for the mint as any call does.

The marker rides `_meta`, outside the tool's arguments, so no input schema,
tool description or capability pin carries it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any, Final, Literal

from common.mcp.refusal import refusal_code
from common.service.supplied_call import in_process_call
from common.telemetry.mcp_middleware import call_meta
from fastmcp.tools import ToolResult

from data_mcp.refusals.refusal import ToolRefusal
from data_mcp.upstream.errors import UpstreamError

# The request `_meta` key a caller marks a background mint under.
MINT_ADMISSION_META_KEY = "org.one.dfo/mint_admission"

# The one value of `MINT_ADMISSION_META_KEY` that changes anything.
BACKGROUND_ADMISSION: Final = "background"

# The header apis reads a mint POST's admission from.
MINT_ADMISSION_HEADER = "X-DFO-Mint-Admission"

# The `constraint_id` apis declines a background mint under, and the key a
# refusal's `fix` carries it on under.
BACKGROUND_DECLINED = "mint_background_declined"
CONSTRAINT_ID_KEY = "constraint_id"

# The structured-content key a background call's result states its outcome
# under: "minted" (apis answered 200), "queued" (202), "posted" (written out,
# with apis' answer still to come) or "joined" (not sent, since a POST of the
# same request was already open).
BACKGROUND_OUTCOME_KEY = "background_mint"

# The span attribute a background call's tool-call span carries.
BACKGROUND_MINT_SPAN_ATTRIBUTE = "dfo.background_mint"

# A mint's admission: `"background"`, or `None` for a foreground mint.
type Admission = Literal["background"] | None


def requested_admission() -> Admission:
    """`"background"` when the current call's `_meta` (`common.telemetry.mcp_middleware.
    call_meta`) asks for a background mint and the harness sent it, in process
    (`common.service.supplied_call.in_process_call`). `None` for any other value, no
    value, or a call over HTTP."""
    if not in_process_call():
        return None
    meta = call_meta()
    if not meta or meta.get(MINT_ADMISSION_META_KEY) != BACKGROUND_ADMISSION:
        return None
    return BACKGROUND_ADMISSION


def admission_headers(admission: Admission) -> dict[str, str]:
    """The headers a mint POST sends for `admission`: none for a foreground mint."""
    return {} if admission is None else {MINT_ADMISSION_HEADER: admission}


def declined_in_background(refusal: ToolRefusal, exc: UpstreamError) -> ToolRefusal:
    """`refusal`, made from `exc`, with `exc`'s `constraint_id` added to its
    `fix` when apis declined a background mint; unchanged otherwise."""
    if exc.extensions.get(CONSTRAINT_ID_KEY) != BACKGROUND_DECLINED:
        return refusal
    return dataclasses.replace(refusal, fix={**refusal.fix, CONSTRAINT_ID_KEY: BACKGROUND_DECLINED})


def background_result(
    *, spec_id: str, outcome: Literal["minted", "queued", "posted", "joined"]
) -> ToolResult:
    """A background call's answer once its mint POST has been written out, or
    answered, or at once when an open POST of the same request mints it."""
    return ToolResult(
        content=f"Background mint of {spec_id}: {outcome}.",
        structured_content={"spec_id": spec_id, BACKGROUND_OUTCOME_KEY: outcome},
    )


def background_outcome(structured: Mapping[str, Any] | None) -> str:
    """A background call's answer as one word, from its structured content:
    its `BACKGROUND_OUTCOME_KEY` (`"minted"`, `"queued"`, `"posted"` or `"joined"`),
    `"declined"` when apis had no room for it, the refusal's code otherwise, or
    `"answered"` for an answer that is none of these."""
    body = structured or {}
    if outcome := body.get(BACKGROUND_OUTCOME_KEY):
        return str(outcome)
    fix = body.get("fix")
    if isinstance(fix, Mapping) and fix.get(CONSTRAINT_ID_KEY) == BACKGROUND_DECLINED:
        return "declined"
    return refusal_code(body) or "answered"
