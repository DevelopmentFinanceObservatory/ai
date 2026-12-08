"""`frame_words`: a `describe_frame` view as the text a model reads.

A view is one of dfo-apis' three frame view bodies (`FrameStructuralViewResponse`,
`FrameDimensionValuesResponse`, `FrameFilteredViewResponse`), with the frame's
`spec_id` and `content_version` when the call named a `spec_` id alone, and a
`FRAME_NOTE_KEY` sentence when the frame was built again. The view itself rides in `structuredContent` for the
harness's readers; this text carries what the model chooses from.

A listed value prints by the label the view's `labels` gives it, since a step resolves
a label to its value. It keeps its id in brackets where a later call takes the id: a
measure or source, which `describe` explains by id (`_DESCRIBED`), and a value whose
label another value of the same dimension shares, which a step refuses as ambiguous.
A value with no label prints its id.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from common.mcp.frame_line import frame_line
from common.reading.periods import span_words

from presentation_mcp.assembler.contract import FRAME_NOTE_KEY

# The most values a dimension lists in a frame's overview. A dimension with more
# prints its count and the call that lists them all.
LISTED_VALUES = 8

_GRAIN_WORDS: Mapping[str, str] = {"year": "Yearly", "month": "Monthly", "day": "Daily"}

# The dimensions whose values `describe` explains by id: the measure and its source.
_DESCRIBED = frozenset({"stat_var", "provenance"})
_DESCRIBE_SENTENCE = "Pass an id in brackets to describe for what it means."
_SHARED_SENTENCE = "A step takes the id in brackets where two values share a label."


def _labels(view: Mapping[str, Any]) -> Mapping[str, str]:
    labels = view.get("labels")
    if not isinstance(labels, Mapping):
        return {}
    return {str(value): str(label) for value, label in labels.items() if label}


def _printed_values(
    name: str, values: Sequence[str], labels: Mapping[str, str], *, counted: Mapping[str, str]
) -> tuple[list[str], set[str]]:
    """`values` of dimension `name` as they print, and the sentences saying what a
    bracketed id among them is for. A label is shared when two values of `counted`, the
    labels of that one dimension, carry it, since a step resolves a label within a
    column and a query lists only the values it matched."""
    shared = Counter(counted.values())
    printed: list[str] = []
    reasons: set[str] = set()
    for value in values:
        label = labels.get(value)
        if label is None:
            printed.append(value)
        elif shared[label] > 1:
            reasons.add(_SHARED_SENTENCE)
            printed.append(f"{label} ({value})")
        elif name in _DESCRIBED:
            reasons.add(_DESCRIBE_SENTENCE)
            printed.append(f"{label} ({value})")
        else:
            printed.append(label)
    return printed, reasons


def _reason_lines(reasons: set[str]) -> list[str]:
    return [sentence for sentence in (_DESCRIBE_SENTENCE, _SHARED_SENTENCE) if sentence in reasons]


def frame_words(view: Mapping[str, Any]) -> str:
    """The lines a model reads for `view`: the frame's pair when the call named a
    `spec_` id alone, then what the view holds, then the rebuilt frame's note."""
    lines: list[str] = []
    spec_id, content_version = view.get("spec_id"), view.get("content_version")
    if isinstance(spec_id, str) and isinstance(content_version, str):
        lines.append(frame_line(spec_id=spec_id, content_version=content_version))
    if isinstance(view.get("dimension"), str):
        lines.extend(_values_lines(view))
    else:
        lines.extend(_overview_lines(view))
    note = view.get(FRAME_NOTE_KEY)
    if isinstance(note, str) and note:
        lines.append(note)
    return "\n".join(lines)


def _overview_lines(view: Mapping[str, Any]) -> list[str]:
    """The period line and one line per dimension of a structural or query-filtered
    view. A filtered view's dimension carries `matched_count` in place of
    `total_count`, and one no value matched is left out."""
    lines = [_period_line(view)]
    labels, reasons = _labels(view), set[str]()
    dimensions = [d for d in view.get("dimensions") or () if isinstance(d, Mapping)]
    filtered = any("matched_count" in d for d in dimensions)
    for dimension in dimensions:
        line = _dimension_line(dimension, labels=labels, reasons=reasons)
        if line is not None:
            lines.append(line)
    if filtered and len(lines) == 1:
        lines.append("No value matches the query.")
    lines.extend(_reason_lines(reasons))
    if view.get("selects_per_period") is True:
        lines.append("Each period keeps only the entities its rank kept.")
    return lines


def _period_line(view: Mapping[str, Any]) -> str:
    grain = str(view.get("period_grain") or "")
    lead = f"{_GRAIN_WORDS.get(grain, grain.capitalize() or 'Periodic')} data"
    coverage = view.get("coverage")
    if not isinstance(coverage, Sequence) or len(coverage) != 2:
        return f"{lead}, with no periods held."
    start, end = coverage
    span = span_words(start, end) if grain == "year" else _span(start, end)
    return f"{lead}, {span}." if span else f"{lead}."


def _span(start: Any, end: Any) -> str:
    return str(start) if start == end else f"{start} to {end}"


def _dimension_line(
    dimension: Mapping[str, Any], *, labels: Mapping[str, str], reasons: set[str]
) -> str | None:
    """One dimension as `name: value, value`, or its count and the call that lists
    its values when it holds more than `LISTED_VALUES`. A dimension with no values
    is left out."""
    name = str(dimension.get("name"))
    values = [str(v) for v in dimension.get("values") or ()]
    count = dimension.get("matched_count", dimension.get("total_count", len(values)))
    if not isinstance(count, int) or count == 0 or not values:
        return None
    if count > LISTED_VALUES or dimension.get("truncated") is True or count > len(values):
        return (
            f'{name}: {count} values. Ask again with dimension "{name}" to list them, '
            "or with query to find values whose id contains your text."
        )
    own = {value: labels[value] for value in values if value in labels}
    printed, used = _printed_values(name, values, labels, counted=own)
    reasons |= used
    return f"{name}: {', '.join(printed)}"


def _values_lines(view: Mapping[str, Any]) -> list[str]:
    """A one-dimension view: its value count, then every value on its own line."""
    name = str(view.get("dimension"))
    values = [str(v) for v in view.get("values") or ()]
    if not values:
        return [f"{name}: no values."]
    noun = "value" if len(values) == 1 else "values"
    labels = _labels(view)
    printed, reasons = _printed_values(name, values, labels, counted=labels)
    listed = [f"- {value}" for value in printed]
    return [f"{name}: {len(values)} {noun}.", *listed, *_reason_lines(reasons)]
