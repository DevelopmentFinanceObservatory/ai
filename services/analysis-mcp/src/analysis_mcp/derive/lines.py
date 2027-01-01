"""What the version of a dataset states of its rows and its `Lines` do not say."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from dfo_analysis_engine.definition.lines import Lines, column_word
from dfo_analysis_engine.definition.values import Makes, makes
from dfo_analysis_engine.vocabulary.place_type import ATTRIBUTE_HEADERS
from dfo_analysis_engine.vocabulary.unit_refs import PERCENT_UNIT, RELATIVE_CHANGE_UNIT
from dfo_frame_grammar.grammar import UnitCell


def step_word(column: str) -> str:
    """`financingProvider_party_class` is `provider_party_class`, and `financingProvider` is
    `provider`.
    """
    return ATTRIBUTE_HEADERS.get(column) or column_word(column)


@dataclass(frozen=True, slots=True, kw_only=True)
class RowFacts:
    """`unbound` are the columns that the definition leaves out and no step can name."""

    unbound: frozenset[str] = frozenset()
    unit: UnitCell | None = None


class NotAnInputError(Exception):
    """No calculation can read the dataset: dfo-apis states no `as_input` for it."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id


def input_facts(dataset: Mapping[str, Any]) -> Mapping[str, Any]:
    if (stated := dataset.get("as_input")) is None:
        raise NotAnInputError(str(dataset["id"]))
    return stated


def dataset_rows(lines: Lines, *, columns: Iterable[str], unit: UnitCell | None) -> RowFacts:
    return RowFacts(unbound=frozenset(map(step_word, columns)) - lines.names, unit=unit)


def step_rows(step: Mapping[str, Any], inputs: Mapping[str, RowFacts]) -> RowFacts:
    source = inputs[step["input"]]
    match makes(step):
        case Makes.SHARE:
            unit = PERCENT_UNIT
        case Makes.RELATIVE_CHANGE:
            unit = RELATIVE_CHANGE_UNIT
        case Makes.QUOTIENT | Makes.POSITION:
            unit = None
        case _:
            unit = source.unit
    if step["op"] == "join" and unit != inputs[step["of"]].unit:
        unit = None
    kept = step["op"] in ("rank", "growth", "filter")
    return RowFacts(unbound=source.unbound if kept else frozenset(), unit=unit)
