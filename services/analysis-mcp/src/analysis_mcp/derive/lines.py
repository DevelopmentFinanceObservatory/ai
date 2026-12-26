"""What one row of a dataset, or of one step over it, stands for: the columns that tell its
lines apart and the periods those lines hold.

dfo-apis states these facts for a dataset in its `as_input`, which `dataset_lines` reads.
`step_lines` gives the lines of one step from those of what it reads, for a calculation that
dfo-apis has not stored.

Columns are named by the words a derived definition uses (`column_word`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES
from dfo_analysis_engine.vocabulary.unit_refs import PERCENT_UNIT, RELATIVE_CHANGE_UNIT
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, ComposedUnit, UnitCell

PERIOD = "period"
_STAT_VAR_PREFIX = "stat_var_"
_PARTY_WORDS = {"origin": "provider", "destination": "recipient", "place": "place"}
PLACE_WORDS = frozenset(_PARTY_WORDS.values())
"""The words of the columns that hold a place or a party."""
PARTIES = PLACE_WORDS - {"place"}
"""The words of the two sides of a flow."""

type Kind = Literal["points", "span", "ratio"]
_ORDINAL = ("position_changes", "positions")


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

    `keys` tell the lines apart, and `columns` hold one member each. `unbound` are the other
    columns of the frame, which its definition leaves out and no step can name, and `summed` the
    code columns that an `aggregate` directly over a base dataset may name all the same. `single`
    holds the keys that name one member, such as a role a filter cut to one code. `kind` is
    dfo-apis' own reading of the periods, and `spans` says that each line has one row labelled
    with a whole span, which a ratio of two spans has too. `one_period` says that every version
    holds one period. `values` says what the values are, in dfo-apis' words: `figures`, `rates`
    of one measure per another, `positions` in a ranking, `position_changes`, or a kind not known
    here. `unit` is the one unit of the values, `None` when it is not known.
    """

    keys: frozenset[str] = frozenset()
    columns: frozenset[str] = frozenset()
    unbound: frozenset[str] = frozenset()
    summed: frozenset[str] = frozenset()
    single: frozenset[str] = frozenset()
    kind: Kind = "points"
    spans: bool = False
    one_period: bool = False
    values: str = "figures"
    unit: UnitCell | None = None

    @property
    def names(self) -> frozenset[str]:
        """Every column a step may name."""
        return self.keys | self.columns

    @property
    def members(self) -> frozenset[str]:
        """The keys that hold, or may hold, several members."""
        return self.keys - self.single

    @property
    def ordinal(self) -> bool:
        """Whether the values are rank positions or differences of them, which are no amounts."""
        return self.values in _ORDINAL

    @property
    def rate(self) -> bool:
        """Whether the values have no sum, as rates and values of an unknown kind have none."""
        return self.values != "figures" and not self.ordinal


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


def dataset_lines(
    dataset: Mapping[str, Any], *, columns: Iterable[str], unit: UnitCell | None
) -> Lines:
    """The lines of `dataset`, from its `as_input`, the role `columns` of its frame and the one
    `unit` of its values. Raises as `input_facts` does."""
    stated = input_facts(dataset)

    def named(state: str) -> frozenset[str]:
        return frozenset(each["name"] for each in stated["columns"] if each["state"] == state)

    keys, single = named("key"), named("single")
    return Lines(
        keys=keys,
        columns=single,
        unbound=frozenset(map(column_word, columns)) - keys - single,
        summed=named("summed"),
        single=frozenset(each["name"] for each in stated["columns"] if each.get("one_member")),
        kind=stated["kind"] if stated["kind"] in ("span", "ratio") else "points",
        spans=stated["spans"],
        one_period=stated["one_period"],
        # Left out where the definition does not tell a rate from an amount, as the unit does.
        values=stated.get("values", "rates" if isinstance(unit, ComposedUnit) else "figures"),
        unit=unit,
    )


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
            lines = _aggregate_lines(step, source)
        case "rank":
            lines = _rank_lines(step, source)
        case "growth":
            relative = step["operation"] == "relative"
            lines = replace(
                source,
                kind="span",
                spans=True,
                one_period=True,
                values="figures" if relative else _changes(source.values),
                unit=RELATIVE_CHANGE_UNIT if relative else source.unit,
            )
        case "filter":
            lines = _filter_lines(step["where"], source)
        case "share" | "compare" | "join":
            lines = _paired_lines(step, source, inputs[step["of"]])
        case op:
            raise ValueError(f"unknown op {op!r}")
    return replace(lines, summed=frozenset())


def _aggregate_lines(step: Mapping[str, Any], source: Lines) -> Lines:
    words = (item["role"] if isinstance(item, Mapping) else item for item in step["by"])
    keys = frozenset(words) - {PERIOD}
    lines = replace(
        source,
        keys=keys,
        columns=frozenset(),
        unbound=frozenset(),
        single=keys - source.members - source.summed,
    )
    if step.get("period") != "all":
        return lines
    return replace(lines, kind="span", spans=True, one_period=True)


def _rank_lines(step: Mapping[str, Any], source: Lines) -> Lines:
    if step.get("per_period"):
        positions = step.get("output") == "position"
        return replace(
            source,
            values="positions" if positions else source.values,
            unit=None if positions else source.unit,
        )
    period = step["period"]
    several = period == "all" or (isinstance(period, Mapping) and "latest" not in period)
    return replace(
        source,
        kind="span" if several else source.kind,
        spans=several or source.spans,
        one_period=True,
    )


def _filter_lines(where: Mapping[str, Any], source: Lines) -> Lines:
    column, codes = where["column"], where.get("in")
    one = len(codes) == 1 if codes is not None else where.get("comparison") == "="
    if one and column == PERIOD:
        return replace(source, one_period=True)
    if one and column in source.keys:
        return replace(source, single=source.single | {column})
    return source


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
            kind="ratio",
            spans=spans,
            one_period=one_period,
            values="rates" if quotient else "figures",
            unit=None if quotient else PERCENT_UNIT,
        )
    if step["op"] == "compare":
        keys = frozenset(pairs) or source.keys
        return replace(
            source,
            keys=keys,
            columns=frozenset(),
            unbound=frozenset(),
            single=keys - (source.members & renamed(of.members)),
            spans=spans,
            one_period=one_period,
            values=_changes(_of_both(source.values, of.values)),
        )
    # A join has only the columns it matches on, one with a single member among them.
    keys = frozenset(pairs) & source.keys
    return replace(
        source,
        keys=keys,
        columns=frozenset(pairs) - source.keys,
        unbound=frozenset(),
        single=keys - (source.members & renamed(of.members)),
        spans=spans,
        one_period=one_period,
        values=_of_both(source.values, of.values),
        unit=source.unit if source.unit == of.unit else None,
    )


def _changes(values: str) -> str:
    """What the differences of `values` are."""
    return "position_changes" if values == "positions" else values


def _of_both(one: str, other: str) -> str:
    """What the values made of two sides are: whatever either side holds that is no amount."""
    ordinal = next((values for values in _ORDINAL if values in (one, other)), None)
    return ordinal or (other if one == "figures" else one)
