"""Bind what a compiled plan says of its frames to the frame a retrieval returns.

The compiler names a role column as the approved source does (a flow axis such as `origin`), and the
frame by the dataset's declared properties (`financingProvider`), which the source does not state.
So the executor learns the columns from `get_data`'s result and respells each later step's
arguments. Only the spelling changes: a role the frame has no column for raises `UnboundColumnError`
before the call.

`_COLUMN_SITES` must list every argument the compiler writes a role column into.
`test_wide_frame.py` fails if a flow-axis name reaches a call.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from functools import partial
from typing import Any

from dfo_analysis_engine.spec.rolling import canonical_populations
from dfo_analysis_engine.vocabulary.place_type import enrichment_columns
from dfo_frame_grammar.grammar import STAT_VAR_COLUMN, normalize_role_keys
from pydantic import JsonValue

from harness.plan.terms.workflow import ToolId

# The parameter every analysis tool reads its first input through. A two-sided tool that leaves its
# second frame parameter out reads this one on both sides.
FRAME_PARAMETER = "frame_ref"

ROLLING_PARAMETER = "rolling"
_POPULATION = "population"
_PAIR = "pair"
_POPULATION_COLUMN_MEMBERS = ("bindings", "levels")


class UnboundColumnError(ValueError):
    """A step names a role the frame it reads has no column for."""


@dataclass(frozen=True, slots=True)
class FrameColumns:
    """The role columns one retrieved frame has. `columns` maps every role column the compiler may
    have written to the frame's, or to `None` when the frame has none.
    """

    role_keys: tuple[str, ...]
    columns: Mapping[str, str | None]

    def column(self, name: str) -> str:
        """`name` as this frame spells it. A name outside `columns`, such as `time_period` in a
        `group_by`, is no role column and comes back unchanged.

        Raises:
            UnboundColumnError: If `name` is a role the frame has no column for.
        """
        if name not in self.columns:
            return name
        bound = self.columns[name]
        if bound is None:
            raise UnboundColumnError(
                f"the frame carries no column for the {name!r} role; its role columns are "
                f"{list(self.role_keys)!r}"
            )
        return bound


def frame_columns(
    *,
    role_keys: Sequence[str],
    axis_by_column: Mapping[str, str | None],
    compiled: Iterable[str],
) -> FrameColumns:
    """Bind each of `compiled` to a column of a frame with `role_keys`: to the column of that name,
    else to the one role column on the flow axis it names. An axis two columns share binds
    neither.
    """
    keys = normalize_role_keys(role_keys)
    by_axis = columns_on_axes(axis_by_column, keys)

    def bound(name: str) -> str | None:
        if name in keys:
            return name
        for suffix in ("_type", "_party_kind"):
            if name.endswith(suffix):
                role = name.removesuffix(suffix)
                role_column = by_axis.get(role, role)
                candidate = f"{role_column}{suffix}" if role_column is not None else None
                return candidate if candidate in keys else None
        return by_axis.get(name)

    return FrameColumns(role_keys=keys, columns={name: bound(name) for name in compiled})


def columns_on_axes(
    axis_by_column: Mapping[str, str | None], columns: Iterable[str]
) -> dict[str, str | None]:
    """The one column of `columns` on each flow axis. An axis two of them share maps to `None`,
    since neither can stand for it.
    """
    present = set(columns)
    by_axis: dict[str, str | None] = {}
    for column, axis in axis_by_column.items():
        if axis is None or column not in present:
            continue
        by_axis[axis] = None if axis in by_axis else column
    return by_axis


class _Form(Enum):
    """Where in one argument's value its column names sit."""

    NAMES = auto()  # a list of column names
    KEYS = auto()  # an object keyed by column name
    ENTITIES = auto()  # an object keyed by column name, each value an entity ref
    VALUES = auto()  # an object whose values are column names
    PREDICATES = auto()  # a list of predicate objects, each naming its `column`
    MEMBERS = auto()  # a list of objects, each naming a `column` and values of it


@dataclass(frozen=True, slots=True)
class _ColumnSite:
    """One argument naming role columns, and the frame parameter whose columns it names. A join's
    `right_keys` name the left frame's columns in its keys and the right frame's in its values.
    """

    parameter: str
    form: _Form
    frame: str


def _analysis(name: str) -> ToolId:
    return ToolId(server="analysis-mcp", name=name)


# `denominator_by`'s keys are the numerator's columns and its values the denominator's.
_DIVIDING_SITES = (
    _ColumnSite("numerator_entity", _Form.ENTITIES, FRAME_PARAMETER),
    _ColumnSite("denominator_entity", _Form.ENTITIES, "denominator_frame_ref"),
    _ColumnSite("numerator_by", _Form.NAMES, FRAME_PARAMETER),
    _ColumnSite("denominator_by", _Form.KEYS, FRAME_PARAMETER),
    _ColumnSite("denominator_by", _Form.VALUES, "denominator_frame_ref"),
)

_COLUMN_SITES: Mapping[ToolId, tuple[_ColumnSite, ...]] = {
    _analysis("aggregate"): (
        _ColumnSite("group_by", _Form.NAMES, FRAME_PARAMETER),
        _ColumnSite("leave_out", _Form.MEMBERS, FRAME_PARAMETER),
    ),
    _analysis("growth"): (_ColumnSite("entity_by", _Form.NAMES, FRAME_PARAMETER),),
    _analysis("rank"): (_ColumnSite("rank_by", _Form.NAMES, FRAME_PARAMETER),),
    _analysis("filter"): (_ColumnSite("predicates", _Form.PREDICATES, FRAME_PARAMETER),),
    _analysis("join"): (
        _ColumnSite("join_keys", _Form.NAMES, FRAME_PARAMETER),
        _ColumnSite("right_keys", _Form.KEYS, FRAME_PARAMETER),
        _ColumnSite("right_keys", _Form.VALUES, "right_frame_ref"),
    ),
    _analysis("compare"): (
        _ColumnSite("left_entity", _Form.ENTITIES, FRAME_PARAMETER),
        _ColumnSite("right_entity", _Form.ENTITIES, "right_frame_ref"),
    ),
    _analysis("sum_of"): (
        _ColumnSite("left_entity", _Form.ENTITIES, FRAME_PARAMETER),
        _ColumnSite("right_entity", _Form.ENTITIES, "right_frame_ref"),
    ),
    _analysis("share_of"): _DIVIDING_SITES,
    _analysis("quotient_of"): _DIVIDING_SITES,
}

# Every other verb's output role columns are the ones its arguments name.
_KEEPS_INPUT_ROLES: frozenset[ToolId] = frozenset({_analysis("filter")})


def bound_arguments(
    tool: ToolId,
    arguments: Mapping[str, JsonValue],
    *,
    frames: Mapping[str, FrameColumns | None],
    roots: Mapping[str, Sequence[FrameColumns | None]] | None = None,
) -> dict[str, JsonValue]:
    """`arguments` with every role column they name spelled the way the frame read spells it.

    In `frames`, `None` stands for a frame whose columns are unknown, whose names pass unchanged. A
    rolling step also needs `roots`, the columns of each retrieved frame its newest period is taken
    over, by `spec_id`, since its population names columns of those frames whichever frame the step
    reads.

    Raises:
        UnboundColumnError: If a role has no column in its frame, or a rolling step has no `roots`.
    """
    rewritten = dict(arguments)
    for site in _COLUMN_SITES.get(tool, ()):
        value = rewritten.get(site.parameter)
        if value is None:
            continue
        side = frames[site.frame] if site.frame in frames else frames.get(FRAME_PARAMETER)
        rewritten[site.parameter] = _rewrite(value, site.form, partial(_spelling, sides=(side,)))
    population = rolling_population(rewritten)
    if population is not None:
        if roots is None:
            raise UnboundColumnError(
                "the step is rolling, and its population names columns of the workflow's "
                "retrieved frames, which it was given none of"
            )
        rolling = rewritten[ROLLING_PARAMETER]
        assert isinstance(rolling, dict)
        rewritten[ROLLING_PARAMETER] = {
            **rolling,
            _POPULATION: bound_populations(population, roots=roots),
        }
    return rewritten


@dataclass(frozen=True, slots=True)
class EntityNarrowing:
    frame: str
    column: str
    refs: frozenset[str]


def entity_narrowings(tool: ToolId, arguments: Mapping[str, JsonValue]) -> list[EntityNarrowing]:
    """Each narrowing to named entities that `arguments` make: a side's entity binding, and a
    filter's `category_match`. One on a column no entity sits on, such as `unit`, is listed too,
    and matches no entity's ref.
    """
    narrowings: list[EntityNarrowing] = []
    for site in _COLUMN_SITES.get(tool, ()):
        value = arguments.get(site.parameter)
        if site.form is _Form.ENTITIES and isinstance(value, dict):
            narrowings.extend(
                EntityNarrowing(frame=site.frame, column=column, refs=frozenset({ref}))
                for column, ref in value.items()
                if isinstance(ref, str)
            )
        elif site.form is _Form.PREDICATES and isinstance(value, list):
            narrowings.extend(
                EntityNarrowing(
                    frame=site.frame,
                    column=column,
                    refs=frozenset(ref for ref in refs if isinstance(ref, str)),
                )
                for item in value
                if isinstance(item, dict)
                and item.get("kind") == "category_match"
                and isinstance(column := item.get("column"), str)
                and isinstance(refs := item.get("values"), list)
            )
    return narrowings


def rolling_population(arguments: Mapping[str, JsonValue]) -> list[JsonValue] | None:
    rolling = arguments.get(ROLLING_PARAMETER)
    population = rolling.get(_POPULATION) if isinstance(rolling, dict) else None
    return population if isinstance(population, list) else None


def bound_populations(
    populations: Sequence[JsonValue], *, roots: Mapping[str, Sequence[FrameColumns | None]]
) -> list[JsonValue]:
    """`populations` with every column spelled the way the retrieved frames spell it, in the
    canonical order, which depends on the column names.

    An entry is read against the retrievals of its dataset, whichever frame the step is bound to.

    Raises:
        UnboundColumnError: If an entry names a dataset no retrieval fetched, a role a
            frame has no column for, a role or key two frames spell differently, or two
            roles one frame column has.
    """
    return list(
        canonical_populations(_bound(population, roots=roots) for population in populations)
    )


def _bound(
    population: JsonValue, *, roots: Mapping[str, Sequence[FrameColumns | None]]
) -> dict[str, Any]:
    assert isinstance(population, dict)
    if _PAIR in population:
        left, right = _pair_sides(population)
        keys = population["keys"]
        assert isinstance(keys, dict)
        return {
            _PAIR: [
                [_bound(side, roots=roots) for side in left],
                [_bound(side, roots=roots) for side in right],
            ],
            "keys": {
                _spelling(name, sides=_key_frames(name, left, roots=roots)): _spelling(
                    str(paired), sides=_key_frames(str(paired), right, roots=roots)
                )
                for name, paired in keys.items()
            },
        }
    entry: dict[str, Any] = dict(population)
    sides = _frames_of(population, roots=roots)
    spec_id = population["spec_id"]
    for member in _POPULATION_COLUMN_MEMBERS:
        by_column = population.get(member)
        if not isinstance(by_column, dict):
            continue
        respelled = {_spelling(name, sides=sides): kept for name, kept in by_column.items()}
        if len(respelled) < len(by_column):
            raise UnboundColumnError(
                f"the population of {spec_id} names {sorted(by_column)!r} in its {member}, "
                f"which its frame carries as {sorted(respelled)!r}; one column cannot "
                "stand for two roles"
            )
        entry[member] = respelled
    strict_levels = population.get("strict_levels")
    if isinstance(strict_levels, list):
        entry["strict_levels"] = [_spelling(str(name), sides=sides) for name in strict_levels]
    return entry


def _pair_sides(population: Mapping[str, JsonValue]) -> tuple[list[JsonValue], list[JsonValue]]:
    pair = population[_PAIR]
    assert isinstance(pair, list)
    left, right = pair
    assert isinstance(left, list) and isinstance(right, list)
    return left, right


def _frames_of(
    population: Mapping[str, JsonValue], *, roots: Mapping[str, Sequence[FrameColumns | None]]
) -> Sequence[FrameColumns | None]:
    spec_id = population["spec_id"]
    sides = roots.get(spec_id) if isinstance(spec_id, str) else None
    if not sides:
        raise UnboundColumnError(
            f"a population names {spec_id!r}, which none of the retrievals read fetched"
        )
    return sides


def _key_frames(
    name: str, side: Sequence[JsonValue], *, roots: Mapping[str, Sequence[FrameColumns | None]]
) -> list[FrameColumns | None]:
    """The retrieved frames a pairing's key `name` is read from on one `side`.

    On a nested pairing they are its left side's, and its right side's too unless `name` is one of
    its keys, which the right side has under another column. Of those, the frames that have `name`
    are read, or all when none does.
    """
    frames: list[FrameColumns | None] = []
    for population in side:
        assert isinstance(population, dict)
        if _PAIR not in population:
            frames.extend(_frames_of(population, roots=roots))
            continue
        left, right = _pair_sides(population)
        keys = population["keys"]
        assert isinstance(keys, dict)
        inner = _key_frames(name, left, roots=roots)
        if name not in keys:
            inner += _key_frames(name, right, roots=roots)
        carrying = [frame for frame in inner if frame is None or frame.columns.get(name)]
        frames.extend(carrying or inner)
    return frames


def bound_role_keys(
    tool: ToolId,
    expected: Sequence[str],
    *,
    frame: FrameColumns | None,
    input_role_keys: tuple[str, ...] | None,
) -> tuple[str, ...]:
    """The role keys a step must declare, given the frame it reads.

    A filter keeps every role column of its input. Any other verb declares the `expected` columns as
    `frame` spells them, and each one's enrichment columns (type, kind, class and whole) that its
    input has. A `/v2` result may leave those out.
    """
    if tool in _KEEPS_INPUT_ROLES and input_role_keys is not None:
        return normalize_role_keys(input_role_keys)
    keys = list(expected) if frame is None else [frame.column(name) for name in expected]
    described = {column for key in keys for column in enrichment_columns(key)}
    return normalize_role_keys((*keys, *(described & set(input_role_keys or ()))))


def _one_stat_var(arguments: Mapping[str, JsonValue], input_count: int | None) -> int | None:
    del arguments, input_count
    return 1


def _one_per_side(arguments: Mapping[str, JsonValue], input_count: int | None) -> int | None:
    del arguments, input_count
    return 2


def _of_the_input(arguments: Mapping[str, JsonValue], input_count: int | None) -> int | None:
    del arguments
    return input_count


def _one_when_summed(arguments: Mapping[str, JsonValue], input_count: int | None) -> int | None:
    del input_count
    return 1 if arguments.get("stat_vars") == "sum" else None


def _one_unless_grouped(arguments: Mapping[str, JsonValue], input_count: int | None) -> int | None:
    group_by = arguments.get("group_by")
    grouped = isinstance(group_by, list) and STAT_VAR_COLUMN in group_by
    return input_count if grouped else 1


# The most distinct `StatVar`s each verb's non-empty result has, as dfo-apis' analysis engine
# computes it. `None` from a `get_data` that sums no family: its frame has what the definition
# binds. A `join` has two, or one when both sides have the same `StatVar` under different units or
# facets.
_MOST_STAT_VARS: Mapping[ToolId, Callable[[Mapping[str, JsonValue], int | None], int | None]] = {
    ToolId(server="data-mcp", name="get_data"): _one_when_summed,
    _analysis("aggregate"): _one_unless_grouped,
    _analysis("growth"): _one_stat_var,
    _analysis("rank"): _one_stat_var,
    _analysis("share_of"): _one_stat_var,
    _analysis("join"): _one_per_side,
    _analysis("filter"): _of_the_input,
    _analysis("compare"): _one_stat_var,
    _analysis("sum_of"): _one_stat_var,
    _analysis("quotient_of"): _one_stat_var,
}


def bound_stat_var_count(
    tool: ToolId,
    arguments: Mapping[str, JsonValue],
    *,
    input_stat_var_count: int | None,
) -> int | None:
    """The most distinct `StatVar`s a non-empty result of `tool` may declare. It declares at least
    one, so a bound of 1 fixes the count. `None` when the bound is the input's count and that is
    unknown, and for a retrieval that does not sum its family.
    """
    return _MOST_STAT_VARS[tool](arguments, input_stat_var_count)


def _spelling(name: str, *, sides: Sequence[FrameColumns | None]) -> str:
    spellings = {name if side is None else side.column(name) for side in sides}
    if len(spellings) > 1:
        raise UnboundColumnError(
            f"the {name!r} role is {sorted(spellings)!r} across the frames this step joins; "
            "a key needs one column name on every side"
        )
    (spelling,) = spellings
    return spelling


def _rewrite(value: JsonValue, form: _Form, column: Callable[[str], str]) -> JsonValue:
    """A value not of the shape `form` expects is returned unchanged, for the tool's schema check to
    refuse.
    """
    if form is _Form.NAMES and isinstance(value, list):
        return [column(item) if isinstance(item, str) else item for item in value]
    if form in (_Form.KEYS, _Form.ENTITIES) and isinstance(value, dict):
        return {column(key): item for key, item in value.items()}
    if form is _Form.VALUES and isinstance(value, dict):
        return {key: column(item) if isinstance(item, str) else item for key, item in value.items()}
    if form in (_Form.PREDICATES, _Form.MEMBERS) and isinstance(value, list):
        return [
            {**item, "column": column(name)}
            if isinstance(item, dict) and isinstance(name := item.get("column"), str)
            else item
            for item in value
        ]
    return value
