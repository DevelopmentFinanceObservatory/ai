"""What one row of a dataset, or of one step over it, stands for: the columns that tell its
lines apart and the periods those lines hold.

dfo-apis reads the same facts from a definition to check a posted derive
(`dfo_apis.datasets.analysis.builds.lines`), so `base_lines` reads a public definition as
it does: a role bound to several members, an open role, and a slot bound to a set are
`keys`, and a role bound to one member is a column that tells no line apart. A column
the frame holds and its definition leaves unbound is in neither set there, so no step can
name it. It is `unbound` here, for a refusal to say so.

Columns are named by the words a derived definition uses (`column_word`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, ComposedUnit, UnitCell

PERIOD = "period"
_STAT_VAR_PREFIX = "stat_var_"
_PARTY_WORDS = {"origin": "provider", "destination": "recipient", "place": "place"}

type Kind = Literal["points", "span", "ratio"]


def column_word(column: str) -> str:
    """The word a derived definition names the frame column `column` by: `provider`,
    `recipient` or `place` for a party column, `period` for the time column, the slot of a
    `stat_var_<slot>` column, and any other column as it is."""
    if column == TIME_PERIOD_COLUMN:
        return PERIOD
    if column.startswith(_STAT_VAR_PREFIX):
        return column.removeprefix(_STAT_VAR_PREFIX)
    axis = IDENTITY_KEY_AXES.get(column)
    return column if axis is None else _PARTY_WORDS[axis]


@dataclass(frozen=True, slots=True, kw_only=True)
class Lines:
    """The lines of one dataset or step.

    `keys` and `columns` are the two sets dfo-apis checks a step against. `single` holds
    the keys that name one member all the same, such as a role a filter cut to one code.
    `kind` is dfo-apis' own reading of the periods, and `spans` says that each line has one
    row labelled with a whole span, which a ratio of two spans has too. `one_period` says
    that every version holds one period. `unit` is the one unit of the values, `None` when
    it is not known, and `rate` says that the values are of one measure per another, which
    have no sum.
    """

    keys: frozenset[str] = frozenset()
    columns: frozenset[str] = frozenset()
    unbound: frozenset[str] = frozenset()
    single: frozenset[str] = frozenset()
    kind: Kind = "points"
    spans: bool = False
    one_period: bool = False
    base: bool = False
    unit: UnitCell | None = None
    rate: bool = False

    @property
    def names(self) -> frozenset[str]:
        """Every column a step may name."""
        return self.keys | self.columns

    @property
    def members(self) -> frozenset[str]:
        """The keys that hold, or may hold, several members."""
        return self.keys - self.single


def base_lines(
    definition: Mapping[str, Any],
    *,
    columns: Iterable[str] = (),
    unit: UnitCell | None = None,
) -> Lines:
    """The lines of a base dataset, from its public identity version 2 `definition`.

    Args:
        definition: The dataset's definition, as `GET /v2/datasets/{id}` serves it.
        columns: The role columns of the dataset's frame, which name the ones the
            definition leaves unbound.
        unit: The one unit of the frame's values, when it has one.
    """
    keys = {column_word(role) for role in definition.get("open_roles") or ()}
    single: set[str] = set()
    for role, members in (definition.get("roles") or {}).items():
        several = isinstance(members, list) and len(members) > 1
        (keys if several else single).add(column_word(role))
    slots = (definition.get("shape") or {}).get("slots") or {}
    keys |= {
        slot
        for slot, binding in slots.items()
        if isinstance(binding, Mapping) and len(binding.get("set") or ()) > 1
    }
    window = definition.get("window") or {}
    start, end = window.get("from"), window.get("to")
    return Lines(
        keys=frozenset(keys),
        columns=frozenset(single),
        unbound=frozenset(map(column_word, columns)) - keys - single,
        one_period=window.get("kind") == "latest" or (start is not None and start == end),
        base=True,
        unit=unit,
        rate=isinstance(unit, ComposedUnit),
    )
