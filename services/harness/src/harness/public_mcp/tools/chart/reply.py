"""The text a `chart` call, or a `run_steps` chart step, answers with.

One text block. Its first line names the kind of chart, what happened to it, its
handles and what it shows, worded for the client (`_verb`); an answer with no view and
no image says the user does not see it (`NO_SHOW_CLAUSE`), and where its values are
(`_values_clause`): in the answer for a chart whose summary prints them, through
export_data for a table whose answer names a frame for it, and from describe for a chart
whose summary does not print them. A table's summary prints no rows, and nor does
describe's, so a table whose answer names no frame is told only that its rows are not in
the answer.
A `run_steps` step draws no view and attaches no image, so its first line says whether
the chart can still be shown on this client (`STEP_NOT_SHOWN`, `STEP_NO_VIEW`), and the
plan's answer says how once. A step line keeps the first line up to `LEAD_CHARS`
characters (`harness.public_mcp.tools.steps.run`), so the step's lead puts the handles
and that state first and cuts what the chart shows to fit. A returned step prints the
whole text. The component id reads as
`common.mcp.component_pin.component_pin` writes it, which an MCP Apps view reads back
from the text when a host drops `_meta` (`presentation_mcp/views/view_hydration.js`).
A create's write token is named once, with the one clause a model needs beside it.
A create whose frame presentation-mcp built again at another version
(`presentation_mcp.assembler.contract.WriteReply.frame_note`) names the version asked
for and the one drawn on the next line. Notes on how the values were chosen follow on
their own lines, then presentation-mcp's
summary of the values (`presentation_mcp.projection.projection.summary_lines`). The
text is built from the resolved revision the write's `_meta` carries; it holds no
table and no JSON.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from analysis_mcp.digest.shared import LEAD_CHARS
from common.mcp.component_pin import component_pin
from common.mcp.frame_line import frame_line, parse_frame_line
from presentation_mcp.charts.chart_image import chart_svg
from presentation_mcp.projection.projection import (
    delta_text,
    drawn_text,
    kind_text,
    summary_lines,
    values_unchanged,
)
from presentation_mcp.tools import ViewSupport

logger = logging.getLogger(__name__)

type Action = Literal["create", "revise", "unchanged"]

# What a create's first line says beside the write token it names: the one place a
# model reads the token.
TOKEN_CLAUSE = "Pass both to chart to change it, and keep the token out of replies."
# What a client the server cannot see the capabilities of is told about the view.
UNKNOWN_CLIENT_CLAUSE = "Clients that draw chart views show it to the user."
# What a `run_steps` chart step's line says of the chart, a fact and no instruction,
# since a step's answer draws no view and attaches no image: not shown yet, where the
# one call that answers with the stored chart (a revise that changes nothing,
# `harness.public_mcp.tools.chart.run`) can show it, as a view or as a PNG; or no view,
# on a client that draws none where presentation-mcp makes no image of the chart
# (`presentation_mcp.charts.chart_image.chart_svg`: a table, a headline, a log axis or
# a chart past the image's limits). The plan's answer closes with the instruction for
# this client once (`show_instruction`, `harness.public_mcp.tools.steps.run`).
STEP_NOT_SHOWN = "Not shown yet."
STEP_NO_VIEW = "No view: describe it for its values."
# A table's no-view state where the step's answer names a frame for export_data, and
# where it names none, so no call the model can make gives its rows.
STEP_NO_VIEW_ROWS = "No view: export_data gives its rows."
STEP_NO_VIEW_TABLE = "No view: its rows are not here."
# The instruction a plan's answer closes with when a step's chart is not shown yet: a
# client that declares views gets the view, and one that declares none a PNG; one the
# server cannot see the capabilities of gets the view and no image.
SHOW_INSTRUCTION = "To show a chart, pass its component_id and write_token alone to chart."
SHOW_INSTRUCTION_UNKNOWN = (
    "To show a chart where views draw, pass its component_id and write_token alone to "
    "chart; otherwise describe it."
)
# What an answer with no view and no image says: the user saw nothing. It is followed
# by where the values are: in the answer where it summarises them, else from describe.
NO_SHOW_CLAUSE = (
    "The user does not see it: this client draws no chart views, and no image of it "
    "came with this answer."
)
VALUES_HERE_CLAUSE = "State its values from this answer."
VALUES_FROM_DESCRIBE_CLAUSE = "Pass its component_id to describe for its values."
# A table whose answer names no frame yet: the call for its rows, followed by the frame
# lines its provenance names. A table whose summary already names a frame
# (`parse_frame_line`) carries its own pointer to export_data, and adds no clause; one
# whose provenance names no whole frame either gets `ROWS_ABSENT_CLAUSE` alone.
ROWS_FROM_EXPORT_CLAUSE = (
    "Its rows are not in this answer: call export_data with this frame as frame_ref."
)
ROWS_ABSENT_CLAUSE = "Its rows are not in this answer."
# The component types whose summary prints their values; a table's prints its size.
_VALUED_TYPES = frozenset({"line_chart", "bar_chart", "stat_card"})
_TABLE = "table"


def reply_text(
    *,
    envelope: Mapping[str, Any] | None,
    action: Action,
    views: ViewSupport,
    component_id: str | None,
    revision: int | None,
    write_token: str | None = None,
    image: bool = False,
    notes: Sequence[str] = (),
    changed: Sequence[Mapping[str, Any]] = (),
    step: bool = False,
    frame_note: str | None = None,
) -> str:
    """The chart's answer as text.

    Args:
        envelope: The resolved revision the reply's `_meta` carries, `None` when it
            carries none, which leaves the first line alone.
        action: `create` for a new component, `revise` for a patch, `unchanged` for a
            revise that wrote nothing.
        views: What the client declared about drawing views.
        component_id: The component the call wrote or read; `None` when the reply
            names none, which leaves the handles out.
        revision: Its revision, which the pin names.
        write_token: A create's token, named once with `TOKEN_CLAUSE`.
        image: Whether the answer attaches the chart as a PNG.
        notes: Sentences on how the values were chosen, each on its own line.
        changed: A revise's `changed` entries; a revise whose changes leave the
            values as they were (`values_unchanged`) names them and gives no summary.
        step: Whether the chart ran as a `run_steps` step, whose answer draws no view
            and attaches no image (`_step_lead`).
        frame_note: presentation-mcp's sentence naming the frame version a create
            asked for and the one it drew in its place, on the line after the lead.
    """
    noted = [frame_note] if frame_note else []
    if step:
        return _step_text(
            envelope=envelope,
            action=action,
            component_id=component_id,
            write_token=write_token,
            notes=[*noted, *notes],
            changed=changed,
            views=views,
            imaged=_has_image(envelope) if views is ViewSupport.UNDECLARED else False,
        )
    ids = _ids(component_id=component_id, revision=revision, write_token=write_token)
    verb = _verb(action, views, image=image)
    unseen = views is ViewSupport.UNDECLARED and not image
    if envelope is None:
        lead = f"Chart {verb}{ids}."
        if write_token is not None:
            lead = f"{lead} {TOKEN_CLAUSE}"
        if unseen:
            lead = f"{lead} {NO_SHOW_CLAUSE} {VALUES_FROM_DESCRIBE_CLAUSE}"
        return "\n".join([lead, *noted, *notes])
    component = envelope.get("component") or {}
    kind = kind_text(component)
    if action == "revise" and values_unchanged(str(component.get("type")), changed):
        lead = f"{kind} {verb}{ids}: {delta_text(changed)}."
        clause, frames = _values_clause(envelope, summary=[], following=[*noted, *notes])
        if unseen:
            lead = " ".join(part for part in (lead, NO_SHOW_CLAUSE, clause) if part)
        return "\n".join([lead, *(frames if unseen else []), *noted, *notes])
    try:
        lead = f"{kind} {verb}{ids}, showing {drawn_text(envelope)}."
        summary = summary_lines(envelope)
    except (KeyError, TypeError, ValueError, AttributeError):
        logger.exception("chart: summarising the revision of %s failed", component_id)
        lead, summary = f"{kind} {verb}{ids}.", []
    if write_token is not None:
        lead = f"{lead} {TOKEN_CLAUSE}"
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
    """Where an unseen chart's values are, and the frame lines that clause names, given
    presentation-mcp's `summary` and every line that follows the lead (`following`): in
    the answer for a type whose summary prints them (`_VALUED_TYPES`) when there is one;
    for a table, nothing where the following lines already name a frame
    (`_names_a_frame`), else export_data with the frames its provenance names
    (`_input_frames`), else only that its rows are not in the answer; else from
    describe."""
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
    """Whether any of `lines` names a frame as `frame_line` writes it."""
    return any(parse_frame_line(line) is not None for line in lines)


def _input_frames(envelope: Mapping[str, Any]) -> list[str]:
    """A `frame_line` per whole `spec_id` and `content_version` pair the envelope's
    provenance names as its inputs."""
    inputs = (envelope.get("provenance") or {}).get("inputs") or ()
    return [
        frame_line(spec_id=frame["spec_id"], content_version=frame["content_version"])
        for frame in inputs
        if isinstance(frame, Mapping)
        and isinstance(frame.get("spec_id"), str)
        and isinstance(frame.get("content_version"), str)
    ]


def _has_image(envelope: Mapping[str, Any] | None) -> bool:
    """Whether presentation-mcp makes an image of the chart `envelope` resolves to, so
    the call a step names shows it on a client that draws no views. A render can still
    fail when that call runs; its answer then says so (`NO_SHOW_CLAUSE`)."""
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
    action: Action,
    component_id: str | None,
    write_token: str | None,
    notes: Sequence[str],
    changed: Sequence[Mapping[str, Any]],
    views: ViewSupport,
    imaged: bool,
) -> str:
    """A `run_steps` chart step's answer: `_step_lead`, then the notes and the summary
    of the values, as a chart's own answer has them. `views` and `imaged`, whether
    presentation-mcp makes an image of the chart, decide what the lead says the show
    call does."""
    component = (envelope or {}).get("component") or {}
    kind = "Chart" if envelope is None else kind_text(component)
    tail, summary = None, []
    if envelope is not None:
        if action == "revise" and values_unchanged(str(component.get("type")), changed):
            delta = delta_text(changed)
            tail = f"{delta[0].upper()}{delta[1:]}."
        else:
            try:
                tail = f"It shows {drawn_text(envelope)}."
                summary = summary_lines(envelope)
            except (KeyError, TypeError, ValueError, AttributeError):
                logger.exception("chart: summarising the revision of %s failed", component_id)
    lead = _step_lead(
        kind=kind,
        action=action,
        component_id=component_id,
        write_token=write_token,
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
    action: Action,
    component_id: str | None,
    write_token: str | None,
    tail: str | None,
    views: ViewSupport = ViewSupport.DECLARED,
    imaged: bool = False,
    table: bool = False,
    framed: bool = False,
) -> str:
    """A step's first line: the kind, what happened, the handles and whether the chart
    can still be shown (`show_state`), each whole, then `tail`, what the chart shows, cut
    at a word and closed with " ..." so the line keeps within `LEAD_CHARS`. A tail with
    no room is left out. Such as "Line chart made (component_id=`cmp_1`, private
    write_token=cmw_1). Not shown yet. It shows disbursements for Ethiopia, 2015 to
    2024." The token is marked private, and the plan's answer says once to keep write
    tokens out of replies. The revision is left out: the call that shows the chart shows
    the latest one."""
    done = {"create": "made", "revise": "revised", "unchanged": "unchanged"}[action]
    state = show_state(views, imaged=imaged, table=table, framed=framed)
    if component_id is None:
        head = f"{kind} {done}."
    elif write_token is not None:
        handles = f"component_id=`{component_id}`, private write_token={write_token}"
        head = f"{kind} {done} ({handles}). {state}"
    else:
        head = f"{kind} {done} (component_id=`{component_id}`). {state}"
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
    """What a step's line says of its chart: not shown yet where the call that shows
    it returns a view (a client that declares views, or one the server cannot see the
    capabilities of) or a PNG (one that declares none, where presentation-mcp makes an
    image of the chart); else no view, with where its values are. A `table` prints no
    rows in its summary or through describe, so its rows come from export_data where
    the step's answer names a frame for it (`framed`), and from no call otherwise; any
    other chart's values come from describe."""
    if views is ViewSupport.UNDECLARED and not imaged:
        if table:
            return STEP_NO_VIEW_ROWS if framed else STEP_NO_VIEW_TABLE
        return STEP_NO_VIEW
    return STEP_NOT_SHOWN


def show_instruction(views: ViewSupport) -> str:
    """How to show a chart a step left not shown yet, on this client."""
    return SHOW_INSTRUCTION_UNKNOWN if views is ViewSupport.UNKNOWN else SHOW_INSTRUCTION


def _ids(*, component_id: str | None, revision: int | None, write_token: str | None) -> str:
    """The handles in brackets after a space, such as " (component_id=`cmp_1`,
    revision 1, write_token=cmw_1)", the pin as `component_pin` writes it; empty when
    the reply names no component."""
    if component_id is None:
        return ""
    if revision is None:
        handle = f"component_id={component_id}"
    else:
        handle = f"component_id={component_pin(component_id=component_id, revision=revision)}"
    handles = handle if write_token is None else f"{handle}, write_token={write_token}"
    return f" ({handles})"


def _verb(action: Action, views: ViewSupport, *, image: bool) -> str:
    """What happened to the chart, in the client's terms: drawn for a client that
    draws views, attached as a PNG where the answer attaches one, made otherwise. An
    unchanged chart is shown again the same ways."""
    done = {"create": "made", "revise": "revised", "unchanged": "unchanged"}[action]
    if image:
        return f"{done} and attached as a PNG"
    if views is ViewSupport.DECLARED:
        return {"create": "drawn", "revise": "revised", "unchanged": "unchanged and drawn"}[
            action
        ] + " for the user"
    return done
