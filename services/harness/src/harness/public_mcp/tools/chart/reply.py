"""The text a `chart` call, or a `run_steps` chart step, answers with.

An MCP Apps view reads the component id back from the text when a host drops `_meta`
(`presentation_mcp/views/view_hydration.js`), so it is written as `component_pin` gives it. No
answer names a write token.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from analysis_mcp.digest.shared import LEAD_CHARS
from common.mcp.component_pin import component_pin
from common.mcp.frame_line import frame_line, parse_frame_line
from presentation_mcp.charts.chart_image import chart_svg
from presentation_mcp.projection.projection import (
    drawn_text,
    kind_text,
    summary_lines,
)
from presentation_mcp.tools import ViewSupport

logger = logging.getLogger(__name__)

# For a client whose capabilities the server cannot see.
UNKNOWN_CLIENT_CLAUSE = "Clients that draw chart views show it to the user."
# A fact and no instruction, since a step draws no view and attaches no image. A `chart` call with
# the step's arguments returns the same chart and can show it. The plan's answer closes with the
# instruction once.
STEP_NOT_SHOWN = "Not shown yet."
STEP_NO_VIEW = "No view: describe it for its values."
# A table's rows come from no call the model can make when its answer names no dataset frame, since
# download_data refuses computed `ops_` frames.
STEP_NO_VIEW_ROWS = "No view: download_data gives its rows."
STEP_NO_VIEW_TABLE = "No view: its rows are not here."
# Closes a plan's answer when a step's chart is not shown yet.
SHOW_INSTRUCTION = (
    "To show a step's chart, call chart with that step's args and its frame as a "
    "{spec_id, content_version} pair; the same call returns the same chart for 24 hours."
)
SHOW_INSTRUCTION_UNKNOWN = (
    "To show a step's chart where views draw, call chart with that step's args and its "
    "frame as a {spec_id, content_version} pair; otherwise describe it."
)
# For an answer with no view and no image. Where the values are follows it.
NO_SHOW_CLAUSE = (
    "The user does not see it: this client draws no chart views, and no image of it "
    "came with this answer."
)
VALUES_HERE_CLAUSE = "Its values are in this answer."
VALUES_FROM_DESCRIBE_CLAUSE = "Pass its component_id to describe for its values."
# For a table whose summary names no frame, followed by the frames its provenance names.
ROWS_FROM_EXPORT_CLAUSE = (
    "Its rows are not in this answer: call download_data with this frame as frame_ref."
)
ROWS_ABSENT_CLAUSE = "Its rows are not in this answer."
# The types whose summary prints their values. A table's prints its size.
_VALUED_TYPES = frozenset({"line_chart", "bar_chart", "stat_card"})
_TABLE = "table"


def reply_text(
    *,
    envelope: Mapping[str, Any] | None,
    views: ViewSupport,
    component_id: str | None,
    revision: int | None,
    image: bool = False,
    notes: Sequence[str] = (),
    step: bool = False,
    frame_note: str | None = None,
) -> str:
    """The chart's answer as text.

    Args:
        envelope: The resolved revision, `None` when the reply has none, which leaves the first
            line alone.
        notes: Sentences on how the values were chosen, each on its own line.
        step: Whether the chart ran as a `run_steps` step.
        frame_note: presentation-mcp's sentence on a frame version it drew in place of the one
            asked for.
    """
    noted = [frame_note] if frame_note else []
    if step:
        return _step_text(
            envelope=envelope,
            component_id=component_id,
            notes=[*noted, *notes],
            views=views,
            imaged=_has_image(envelope) if views is ViewSupport.UNDECLARED else False,
        )
    ids = _ids(component_id=component_id, revision=revision)
    verb = _verb(views, image=image)
    unseen = views is ViewSupport.UNDECLARED and not image
    if envelope is None:
        lead = f"Chart {verb}{ids}."
        if unseen:
            lead = f"{lead} {NO_SHOW_CLAUSE} {VALUES_FROM_DESCRIBE_CLAUSE}"
        return "\n".join([lead, *noted, *notes])
    component = envelope.get("component") or {}
    kind = kind_text(component)
    try:
        lead = f"{kind} {verb}{ids}, showing {drawn_text(envelope)}."
        summary = summary_lines(envelope)
    except (KeyError, TypeError, ValueError, AttributeError):
        logger.exception("chart: summarising the revision of %s failed", component_id)
        lead, summary = f"{kind} {verb}{ids}.", []
    if views is ViewSupport.UNKNOWN:
        lead = f"{lead} {UNKNOWN_CLIENT_CLAUSE}"
    frames: list[str] = []
    if unseen:
        clause, frames = _values_clause(
            envelope, summary=summary, following=[*noted, *notes, *summary]
        )
        lead = " ".join(part for part in (lead, NO_SHOW_CLAUSE, clause) if part)
    return "\n".join([lead, *frames, *noted, *(note for note in notes if note), *summary])


def _values_clause(
    envelope: Mapping[str, Any], *, summary: Sequence[str], following: Sequence[str]
) -> tuple[str, list[str]]:
    """Where an unseen chart's values are, and the frame lines that clause names.

    A table's summary prints no rows, so they are in download_data when a frame is named, and in no
    answer otherwise.
    """
    type_ = (envelope.get("component") or {}).get("type")
    if type_ in _VALUED_TYPES and summary:
        return VALUES_HERE_CLAUSE, []
    if type_ == _TABLE:
        if _names_a_frame(following):
            return "", []
        if frames := _input_frames(envelope):
            return ROWS_FROM_EXPORT_CLAUSE, frames
        return ROWS_ABSENT_CLAUSE, []
    return VALUES_FROM_DESCRIBE_CLAUSE, []


def _names_a_frame(lines: Sequence[str]) -> bool:
    return any(
        (pair := parse_frame_line(line)) is not None and _is_dataset(pair[0]) for line in lines
    )


def _input_frames(envelope: Mapping[str, Any]) -> list[str]:
    """A line per whole dataset frame the provenance names, since download_data has no computed one."""
    inputs = (envelope.get("provenance") or {}).get("inputs") or ()
    return [
        frame_line(spec_id=frame["spec_id"], content_version=frame["content_version"])
        for frame in inputs
        if isinstance(frame, Mapping)
        and isinstance(frame.get("spec_id"), str)
        and _is_dataset(frame["spec_id"])
        and isinstance(frame.get("content_version"), str)
    ]


def _is_dataset(spec_id: str) -> bool:
    return spec_id.startswith("spec_")


def _has_image(envelope: Mapping[str, Any] | None) -> bool:
    """Whether presentation-mcp makes an image of this chart. A render can still fail later."""
    if envelope is None:
        return False
    try:
        return chart_svg(envelope) is not None
    except (KeyError, TypeError, ValueError, AttributeError):
        logger.exception("chart: laying out the image of a resolved revision failed")
        return False


def _step_text(
    *,
    envelope: Mapping[str, Any] | None,
    component_id: str | None,
    notes: Sequence[str],
    views: ViewSupport,
    imaged: bool,
) -> str:
    component = (envelope or {}).get("component") or {}
    kind = "Chart" if envelope is None else kind_text(component)
    tail, summary = None, []
    if envelope is not None:
        try:
            tail = f"It shows {drawn_text(envelope)}."
            summary = summary_lines(envelope)
        except (KeyError, TypeError, ValueError, AttributeError):
            logger.exception("chart: summarising the revision of %s failed", component_id)
    lead = _step_lead(
        kind=kind,
        component_id=component_id,
        tail=tail,
        views=views,
        imaged=imaged,
        table=component.get("type") == _TABLE,
        framed=_names_a_frame([*notes, *summary]),
    )
    return "\n".join([lead, *(note for note in notes if note), *summary])


def _step_lead(
    *,
    kind: str,
    component_id: str | None,
    tail: str | None,
    views: ViewSupport = ViewSupport.DECLARED,
    imaged: bool = False,
    table: bool = False,
    framed: bool = False,
) -> str:
    """A step's first line, with `tail` cut so the line keeps within `LEAD_CHARS`.

    The handle and show state come first and whole, since a step line keeps only its start.
    """
    state = show_state(views, imaged=imaged, table=table, framed=framed)
    if component_id is None:
        head = f"{kind} made."
    else:
        head = f"{kind} made (component_id=`{component_id}`). {state}"
    if tail is None:
        return head
    whole = f"{head} {tail}"
    if len(whole) <= LEAD_CHARS:
        return whole
    cut = whole[: LEAD_CHARS - 4].rsplit(" ", 1)[0].rstrip(":.,; ")
    return f"{cut} ..." if len(cut) > len(head) + len(" It shows") else head


def show_state(
    views: ViewSupport, *, imaged: bool, table: bool = False, framed: bool = False
) -> str:
    """Whether a step's chart can still be shown on this client, and otherwise where its values are."""
    if views is ViewSupport.UNDECLARED and not imaged:
        if table:
            return STEP_NO_VIEW_ROWS if framed else STEP_NO_VIEW_TABLE
        return STEP_NO_VIEW
    return STEP_NOT_SHOWN


def show_instruction(views: ViewSupport) -> str:
    if views is ViewSupport.UNKNOWN:
        return SHOW_INSTRUCTION_UNKNOWN
    return SHOW_INSTRUCTION


def _ids(*, component_id: str | None, revision: int | None) -> str:
    if component_id is None:
        return ""
    if revision is None:
        handle = f"component_id={component_id}"
    else:
        handle = f"component_id={component_pin(component_id=component_id, revision=revision)}"
    return f" ({handle})"


def _verb(views: ViewSupport, *, image: bool) -> str:
    """What happened to the chart, in the client's terms: drawn, attached or made."""
    if image:
        return "made and attached as a PNG"
    if views is ViewSupport.DECLARED:
        return "drawn for the user"
    return "made"
