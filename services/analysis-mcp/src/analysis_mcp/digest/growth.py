"""The digest of a `growth` result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_analysis_engine.artifact import Exclusion, Time
from dfo_analysis_engine.execution_identity import ExecutionIdentity
from dfo_analysis_engine.unit_refs import PERCENT_UNIT, RELATIVE_CHANGE_UNIT

from analysis_mcp.digest.shared import (
    _MAGNITUDE_SELECTION,
    _artifact_sections,
    _derived_note,
    _format_number,
    _identity_block,
    _key_text,
    _per_cent_figure,
    _points_places,
    _points_text,
    _signed_figure,
    _time_line,
    _truncation_note,
    _unit_text,
    result_warnings_block,
)
from analysis_mcp.summary.models import EntityGrowth, GrowthFacts


def _signed_number_text(value: float) -> str:
    """`_format_number`, with an explicit leading `+` for a non-negative
    value -- `repr`'s own text already carries the `-` for a negative one,
    so nothing is added there. Used for an absolute growth's difference,
    where the sign is the point (an increase vs. a decrease) and a relative
    growth's per cent reading does not apply."""
    text = _format_number(value)
    return text if text.startswith("-") else f"+{text}"


def _places_text(value: float) -> str:
    """An ordinal growth's own difference, stated in words rather than left
    as a bare signed number: 12th -> 5th is `-7`, and a negative number for
    an improvement is the single most misreadable value this toolkit
    produces. `"N places better"` for a negative change (the rank number
    went down), `"N places worse"` for a positive one, `"no change"` at
    zero. `value` is always a whole number of places (a difference of two
    integers), so `int()` never truncates a real fraction here.
    """
    places = abs(int(value))
    unit = "place" if places == 1 else "places"
    if value < 0:
        return f"{places} {unit} better"
    if value > 0:
        return f"{places} {unit} worse"
    return "no change"


def _growth_line(
    growth: EntityGrowth, *, change: str, ordinal: bool, points_places: int | None = None
) -> str:
    key_text = _key_text(growth.entity_key)
    # `ordinal`: the input carried a rank position, so the difference reads
    # in places, in words -- see `_places_text`. `change == "relative"`: a
    # fraction of the start value, read in per cent and followed by the
    # stored number, which is what a filter on the result compares against
    # (+31.6% (value 0.3158)). `change == "absolute"`: a plain signed
    # difference in the input's own unit (stated separately, on
    # `unit_line`) -- a percentage format here would misstate an absolute
    # USD or places difference as a rate.
    if ordinal:
        value_text = _places_text(growth.growth_rate)
    elif change == "relative":
        figure = _signed_figure(_per_cent_figure(growth.growth_rate, places=2))
        value_text = f"{figure}% (value {_format_number(growth.growth_rate)})"
    elif points_places is not None:
        # A difference of two values of a per-cent kind, such as two years of a
        # share or of a growth rate, in percentage points.
        value_text = _points_text(growth.growth_rate, places=points_places, signed=True)
    else:
        value_text = _signed_number_text(growth.growth_rate)
    return (
        f"  {key_text}: {value_text} "
        f"({_format_number(growth.value_start)} -> {_format_number(growth.value_end)})"
    )


def render_growth_digest(
    *,
    window_start: str,
    window_end: str,
    entity_by: Sequence[str],
    result: GrowthFacts,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `GrowthFacts` the analysis runner's reply
    states) into the digest text a successful `growth` tool call returns.

    When the input carried `DerivedMarker.ordinal` (a per-period rank's own
    output, or a growth reading one), every entity's own line and the
    `unit:` line both read in places, in words, rather than as a signed
    number or a bare `None` unit -- see `_places_text`. A relative change is
    a fraction of the start value in `RELATIVE_CHANGE_UNIT`, which the
    `unit:` line states before naming the input's unit. Each entity's line
    reads it in per cent and gives the stored fraction beside it, since a
    filter on the result compares the stored fraction.
    """
    entity_by_text = (
        ", ".join(entity_by) if entity_by else "(none -- the whole frame is one entity)"
    )
    header = f"growth: {window_start}..{window_end}, entity_by {entity_by_text}"

    ordinal = bool(derived and derived.get("ordinal"))
    shown = result.entity_growths.shown
    count = result.entity_growths.count
    points_places = (
        _points_places(result.resolved_unit, derived) if result.change == "absolute" else None
    )
    lines = [
        _growth_line(growth, change=result.change, ordinal=ordinal, points_places=points_places)
        for growth in shown
    ]
    entities_block = "\n".join([f"{count} entit(y/ies):", *lines])
    entities_block += _truncation_note(shown, count, selection=_MAGNITUDE_SELECTION)

    if ordinal:
        unit_line = "unit: absolute change (places)"
    elif result.change == "relative":
        # A rate is a fraction of the start value, whatever the input was
        # measured in.
        input_text = (
            f"input in {_unit_text(result.resolved_unit)}"
            if result.resolved_unit is not None
            else "the input declared no unit"
        )
        unit_line = f"unit: {RELATIVE_CHANGE_UNIT} (a fraction of the start value; {input_text})"
    elif result.resolved_unit == PERCENT_UNIT:
        # A difference of two per cent figures, such as two years of a
        # share_of result or a published "% of GDP" series.
        unit_line = "unit: absolute change (percentage points)"
    elif result.resolved_unit == RELATIVE_CHANGE_UNIT or (
        result.resolved_unit is None and derived is not None and derived.get("dimensionless")
    ):
        # The input was a relative growth rate, a fraction in
        # `RELATIVE_CHANGE_UNIT` or, as a runner before that unit wrote it,
        # with none, so a difference of two rates is a fraction too.
        unit_line = (
            "unit: absolute change (a difference of rates stated as fractions: "
            "0.02 is 2 percentage points)"
        )
    else:
        unit_line = f"unit: absolute change ({_unit_text(result.resolved_unit)})"

    sections = [header, entities_block, unit_line]
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    sections.extend(_artifact_sections(exclusions=exclusions, time_line=_time_line(time)))
    derived_note = _derived_note(derived)
    if derived_note is not None:
        sections.append(derived_note)
    sections.append(
        _identity_block(
            op_spec_hash=op_spec_hash,
            content_version=content_version,
            execution_identity=execution_identity,
        )
    )
    return "\n\n".join(sections)
