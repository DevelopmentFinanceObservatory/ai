"""What a calculation reads of a dataset beside its lines.

dfo-apis states the lines of a dataset in its `as_input` (`input_facts`), and
`dfo_analysis_engine.definition` reads them and gives those of each step over it, by the rules
that dfo-apis judges the posted definition with. `RowFacts` has what the version states and no
definition does, which `step_rows` follows through the same steps.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from dfo_analysis_engine.definition.lines import Lines, column_word
from dfo_analysis_engine.definition.values import Makes, makes
from dfo_analysis_engine.vocabulary.unit_refs import PERCENT_UNIT, RELATIVE_CHANGE_UNIT
from dfo_frame_grammar.grammar import UnitCell, unit_cell_from_json


@dataclass(frozen=True, slots=True, kw_only=True)
class RowFacts:
    """What the rows of one dataset or step have that its `Lines` do not say. `unbound` are the
    columns that its definition leaves out and no step can name, and `unit` the one unit of the
    values, `None` when it is not known."""

    unbound: frozenset[str] = frozenset()
    unit: UnitCell | None = None


class NotAnInputError(Exception):
    """No calculation can read the dataset `dataset_id`: dfo-apis states no `as_input` for it."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id


def input_facts(dataset: Mapping[str, Any]) -> Mapping[str, Any]:
    """The `as_input` of `dataset`, as `GET /v2/datasets/{id}` serves it.

    Raises:
        NotAnInputError: No calculation can read the dataset.
    """
    if (stated := dataset.get("as_input")) is None:
        raise NotAnInputError(str(dataset["id"]))
    return stated


def dataset_rows(lines: Lines, *, columns: Iterable[str], unit: UnitCell | None) -> RowFacts:
    """The facts of the rows of a dataset with `lines`, from the role `columns` of its frame and
    the one `unit` of its values."""
    return RowFacts(unbound=frozenset(map(column_word, columns)) - lines.names, unit=unit)


def step_rows(step: Mapping[str, Any], inputs: Mapping[str, RowFacts]) -> RowFacts:
    """The facts of the rows of the canonical `step`, over those of each input and earlier step
    by name."""
    source = inputs[step["input"]]
    match makes(step):
        case Makes.SHARE:
            unit = PERCENT_UNIT
        case Makes.RELATIVE_CHANGE:
            unit = RELATIVE_CHANGE_UNIT
        case Makes.QUOTIENT | Makes.POSITION:
            unit = None
        case _:
            pin = step.get("unit", step.get("input_unit"))
            unit = unit_cell_from_json(pin) if pin is not None else source.unit
    if step["op"] == "join":
        pin = step.get("of_unit")
        of_unit = unit_cell_from_json(pin) if pin is not None else inputs[step["of"]].unit
        if unit != of_unit:
            unit = None
    kept = step["op"] in ("rank", "growth", "filter")
    return RowFacts(unbound=source.unbound if kept else frozenset(), unit=unit)
