"""What one row of a dataset, or of one step over it, stands for: the columns that tell its
lines apart and the periods those lines hold.

dfo-apis reads the same facts from a definition to check a posted derive
(`dfo_apis.datasets.analysis.builds.lines`). `base_lines` reads a public base definition as it
does: a role bound to several members, an open role, and a slot bound to a set are `keys`, and a
role bound to one member is a column that tells no line apart. A place is a key of a definition
that names no role, bound or open, since that dataset holds every place. Any other column the frame holds and its definition leaves unbound
is in neither set, so no step can name it. It is `unbound` here,
for a refusal to say so. `step_lines` gives the lines of one step from those of what it reads,
and `derived_lines` those of a derived dataset.

Columns are named by the words a derived definition uses (`column_word`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES
from dfo_analysis_engine.vocabulary.unit_refs import PERCENT_UNIT, RELATIVE_CHANGE_UNIT
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, ComposedUnit, UnitCell, UnitRequest

PERIOD = "period"
_STAT_VAR_PREFIX = "stat_var_"
_PARTY_WORDS = {"origin": "provider", "destination": "recipient", "place": "place"}
PLACE_WORDS = frozenset(_PARTY_WORDS.values())
"""The words of the columns that hold a place or a party."""
PARTIES = PLACE_WORDS - {"place"}
"""The words of the two sides of a flow."""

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
    the keys that name one member all the same, such as a role a filter cut to one code, and
    `slots` the keys that are properties of the statistical variables, which a frame holds as
    `stat_var_<slot>` columns. `kind` is dfo-apis' own reading of the periods, and `spans` says
    that each line has one row labelled with a whole span, which a ratio of two spans has too.
    `one_period` says that every version holds one period. `positions` says that the values are
    rank positions, or figures made of them, and `combined` that they are the latter, such as
    the places a member moved. `unit` is the one unit of the values, `None` when it is not known, and
    `rate` says that the values are of one measure per another, which have no sum.
    """

    keys: frozenset[str] = frozenset()
    columns: frozenset[str] = frozenset()
    unbound: frozenset[str] = frozenset()
    single: frozenset[str] = frozenset()
    slots: frozenset[str] = frozenset()
    kind: Kind = "points"
    spans: bool = False
    one_period: bool = False
    positions: bool = False
    combined: bool = False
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
    columns: Iterable[str],
    unit: UnitCell | None = None,
) -> Lines:
    """The lines of a base dataset, from its public identity version 2 `definition`.

    Args:
        definition: The dataset's definition, as `GET /v2/datasets/{id}` serves it.
        columns: The role columns of the dataset's frame, which name the ones the
            definition leaves unbound. A place among them is a key when the definition
            names no role, since the dataset then holds every place.
        unit: The one unit of the frame's values. Left out, it is the unit the definition
            binds, when it binds one.
    """
    opened = {column_word(role) for role in definition.get("open_roles") or ()}
    named = frozenset(map(column_word, columns))
    keys = set(opened)
    single: set[str] = set()
    for role, members in (definition.get("roles") or {}).items():
        several = isinstance(members, list) and len(members) > 1
        (keys if several else single).add(column_word(role))
    if "place" in named and not keys and not single:
        keys.add("place")
    bound = (definition.get("shape") or {}).get("slots") or {}
    slots = (opened - PLACE_WORDS) | {
        slot
        for slot, binding in bound.items()
        if isinstance(binding, Mapping) and len(binding.get("set") or ()) > 1
    }
    window = definition.get("window") or {}
    start, end = window.get("from"), window.get("to")
    unit = _bound_unit(definition) if unit is None else unit
    return Lines(
        keys=frozenset(keys | slots),
        columns=frozenset(single),
        unbound=named - keys - slots - single,
        slots=frozenset(slots),
        one_period=window.get("kind") == "latest" or (start is not None and start == end),
        base=True,
        unit=unit,
        rate=isinstance(unit, ComposedUnit),
    )


def _bound_unit(definition: Mapping[str, Any]) -> UnitCell | None:
    """The one unit `definition` binds: the currency its `unit` converts to, or the unit its
    `facets` name. `None` for each recipient's own currency, a set of units, or none."""
    converted = definition.get("unit")
    if isinstance(converted, Mapping) and isinstance(converted.get("currency"), str):
        return UnitRequest(
            currency=converted["currency"],
            prices=converted["prices"],
            base_year=converted.get("base_year"),
        )
    bound = (definition.get("facets") or {}).get("unit")
    return bound if converted is None and isinstance(bound, str) else None


def pairs_of(by: object) -> dict[str, str]:
    """A step's `by` as the column of `of` each column of `input` pairs with."""
    if by is None:
        return {}
    if isinstance(by, Mapping):
        return {str(one): str(other) for one, other in by.items()}
    words = [by] if isinstance(by, str) else by
    assert isinstance(words, list)
    return {word: word for word in words}


def step_lines(step: Mapping[str, Any], inputs: Mapping[str, Lines]) -> Lines:
    """The lines of `step`, a step of a derived definition with its defaults written out,
    over the lines of each input and earlier step by name."""
    source = inputs[step["input"]]
    match step["op"]:
        case "aggregate":
            return _aggregate_lines(step, source)
        case "rank":
            return _rank_lines(step, source)
        case "growth":
            relative = step["operation"] == "relative"
            return replace(
                source,
                kind="span",
                spans=True,
                one_period=True,
                base=False,
                combined=source.positions,
                unit=RELATIVE_CHANGE_UNIT if relative else source.unit,
                rate=source.rate and not relative,
            )
        case "filter":
            return _filter_lines(step["where"], source)
        case "share" | "compare" | "join":
            return _paired_lines(step, source, inputs[step["of"]])
    raise ValueError(f"unknown op {step['op']!r}")


def _aggregate_lines(step: Mapping[str, Any], source: Lines) -> Lines:
    words = (item["role"] if isinstance(item, Mapping) else item for item in step["by"])
    keys = frozenset(words) - {PERIOD}
    # Directly over a base dataset, a step may name a code column the definition leaves out.
    codes = keys - source.names - PLACE_WORDS if source.base else frozenset[str]()
    lines = replace(
        source,
        keys=keys,
        columns=frozenset(),
        unbound=frozenset(),
        single=keys - source.members - codes,
        slots=(source.slots & keys) | codes,
        base=False,
    )
    if step.get("period") != "all":
        return lines
    return replace(lines, kind="span", spans=True, one_period=True)


def _rank_lines(step: Mapping[str, Any], source: Lines) -> Lines:
    if step.get("per_period"):
        positions = step.get("output") == "position"
        return replace(
            source,
            base=False,
            positions=positions,
            unit=None if positions else source.unit,
            rate=source.rate and not positions,
        )
    period = step["period"]
    several = period == "all" or (isinstance(period, Mapping) and "latest" not in period)
    return replace(
        source,
        kind="span" if several else source.kind,
        spans=several or source.spans,
        one_period=True,
        base=False,
    )


def _filter_lines(where: Mapping[str, Any], source: Lines) -> Lines:
    column, codes = where["column"], where.get("in")
    one = len(codes) == 1 if codes is not None else where.get("comparison") == "="
    if one and column == PERIOD:
        return replace(source, base=False, one_period=True)
    if one and column in source.keys:
        return replace(source, base=False, single=source.single | {column})
    return replace(source, base=False)


def _paired_lines(step: Mapping[str, Any], source: Lines, of: Lines) -> Lines:
    """The lines of a step over two sides, which names each key as its `input` does."""
    pairs = pairs_of(step.get("by"))
    named = {other: one for one, other in pairs.items()}
    spans = source.spans or of.spans
    one_period = source.one_period or of.one_period

    def renamed(words: Iterable[str]) -> frozenset[str]:
        return frozenset(named.get(word, word) for word in words)

    if step["op"] == "share":
        keys = frozenset(pairs)
        quotient = step["operation"] == "quotient"
        return Lines(
            keys=keys,
            single=keys - source.members,
            slots=source.slots & keys,
            kind="ratio",
            spans=spans,
            one_period=one_period,
            unit=None if quotient else PERCENT_UNIT,
            rate=quotient,
        )
    if step["op"] == "compare":
        keys = frozenset(pairs) or source.keys
        return replace(
            source,
            keys=keys,
            columns=frozenset(),
            unbound=frozenset(),
            single=keys - (source.members & renamed(of.members)),
            slots=source.slots & keys,
            spans=spans,
            one_period=one_period,
            positions=source.positions or of.positions,
            combined=source.positions or of.positions,
            base=False,
        )
    # A join has only the columns it matches on, one with a single member among them.
    keys = frozenset(pairs) & source.keys
    return replace(
        source,
        keys=keys,
        columns=frozenset(pairs) - source.keys,
        unbound=frozenset(),
        single=keys - (source.members & renamed(of.members)),
        slots=source.slots & keys,
        spans=spans,
        one_period=one_period,
        positions=source.positions or of.positions,
        combined=source.combined or of.combined,
        base=False,
        unit=source.unit if source.unit == of.unit else None,
        rate=source.rate or of.rate,
    )


def derived_lines(definition: Mapping[str, Any], inputs: Mapping[str, Lines]) -> Lines:
    """The lines of a derived dataset, from its stored `definition` and the lines of its
    inputs by name."""
    lines = dict(inputs)
    for step in definition["steps"]:
        lines[step["as"]] = step_lines(step, lines)
    return lines[definition["steps"][-1]["as"]]
