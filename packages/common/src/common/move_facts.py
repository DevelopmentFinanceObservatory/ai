"""The move facts dfo-apis states over a frame, as far as dfo-ai reads them.

dfo-apis states `move_facts` (`dfo_analysis_engine.engine.move_facts.MoveFacts`) on a
mint manifest and on an analysis verb summary. Version 2 (`MOVE_FACTS_VERSION`) states
`calls`: the `rank` and `growth` calls the engine checked over the frame, each with every
argument but its frame and the refusal code that exact call gives, `None` when it runs.
Every stated call's window ends at `periods.complete_through`, and the engine states none
when that is no calendar year. The other facts describe the frame's measure, periods and
roles, with the refusal code of each `aggregate` sum (`sum_all`, `MoveRole.sum_over`).
`common.next_moves.valid_moves` copies the stated calls and names the other verbs from
the rest. On `/mcp/v2/`, the `run_steps` macros (`harness.mcp_v2.macros`) and `chart`
(`harness.mcp_v2.chart`) read them too. Every reader asks `common.move_verdicts`
whether a call runs over them.

A value outside the contract reads as unknown with one warning (`LineOnly`), as if
dfo-apis had not stated it. A refusal code outside the contract reads as `UNREAD_CODE`,
so the sum it guards reads as refused, and a `calls` entry outside the contract is
dropped on its own. Facts that state no `version` are the
earlier form and state no calls.

Facts of a frame past the engine's cell cap, or whose checks passed their time budget,
state `checked: false`: the facts its columns give, with no `calls` and every sum code
null and unchecked. `checked` is absent when the engine ran its checks. Unchecked facts
state no calls (`MoveFacts.stated_calls`), and their null sum codes say nothing of
whether a sum refuses. Every model ignores fields it does not read.
"""

from __future__ import annotations

import logging
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    JsonValue,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    model_validator,
)

logger = logging.getLogger(__name__)

# The facts shape that states `calls`.
MOVE_FACTS_VERSION = 2
# The code a refusal code outside the contract, or left unstated, reads as: only a stated
# `None` says a sum runs.
UNREAD_CODE = "move_facts_unread"


def _line_only(absent: object) -> WrapValidator:
    """A validator that reads a field as it is stated, or as `absent` with one warning
    when it is outside the contract."""

    def read(value: object, handler: ValidatorFunctionWrapHandler, info: ValidationInfo) -> object:
        try:
            return handler(value)
        except ValidationError:
            logger.warning(
                "dfo-apis stated %s outside the contract; read as absent", info.field_name
            )
            return absent

    return WrapValidator(read)


# A fact read as unknown when malformed, so the call answers as it would had dfo-apis not
# stated it.
LineOnly = _line_only(None)
# A refusal code read as `UNREAD_CODE` when malformed.
_LineOnlyCode = _line_only(UNREAD_CODE)


class MovePeriods(BaseModel):
    """The periods a frame holds: `count` distinct periods from `first` to `last`, and
    `complete_through`, the last period before the first one served partly reported or
    projected. `None` where unknown, and `complete_through` is `None` also when no period
    is complete."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    count: Annotated[int | None, LineOnly] = None
    first: Annotated[str | None, LineOnly] = None
    last: Annotated[str | None, LineOnly] = None
    complete_through: Annotated[str | None, LineOnly] = None


class MoveRole(BaseModel):
    """One entity role: `count` distinct values, and `sum_over`, the refusal code of
    `aggregate` with `group_by=[column, "time_period"]` and `aggregation="sum"`, `None`
    when it runs."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    column: str
    count: int
    sum_over: Annotated[str | None, _LineOnlyCode] = UNREAD_CODE


# The verbs of a stated call that the `Next:` line reads.
_READ_VERBS = ("rank", "growth")


class StatedCall(BaseModel):
    """A call the engine checked over the frame: `verb`, `arguments`, every argument but
    the verb and the frame, in the order the engine states them, and `code`, the refusal
    that exact call gives over the frame, `None` when it runs."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    verb: Literal["rank", "growth"]
    arguments: dict[str, JsonValue]
    code: str | None

    @model_validator(mode="after")
    def _rank_by_is_columns(self) -> Self:
        """A stated `rank` names its columns, one string or a list of strings, whatever
        the frame's roles say."""
        rank_by = self.arguments.get("rank_by")
        columns = [rank_by] if isinstance(rank_by, str) else rank_by
        if self.verb == "rank" and not (
            isinstance(columns, list) and all(isinstance(c, str) for c in columns)
        ):
            raise ValueError("rank_by is neither a string nor a list of strings")
        return self


def _each_call(
    value: object, handler: ValidatorFunctionWrapHandler, info: ValidationInfo
) -> object:
    """`calls` read one entry at a time: an entry outside the contract is dropped with one
    warning and the rest are kept, except an entry whose verb the line does not read
    (`StatedCall.verb`), which is skipped without one. A value that is no list reads as
    no calls."""
    if not isinstance(value, list | tuple):
        logger.warning("dfo-apis stated %s outside the contract; read as absent", info.field_name)
        return ()
    kept: list[StatedCall] = []
    for entry in value:
        verb = entry.get("verb") if isinstance(entry, dict) else None
        if isinstance(verb, str) and verb not in _READ_VERBS:
            continue
        try:
            kept.append(StatedCall.model_validate(entry))
        except ValidationError:
            logger.warning(
                "dfo-apis stated a %s entry outside the contract; dropped", info.field_name
            )
    return handler(kept)


class MoveFacts(BaseModel):
    """The move facts over a frame that its `Next:` line reads.

    `units` and `stat_vars` count the frame's distinct declared units and StatVars.
    `facets_uniform` is whether each facet axis holds at most one value, `composed_unit`
    whether a unit is composed, `ordinal` whether the values are rank positions and
    `dimensionless` whether they are shares. `additive_across_entities` is whether a sum
    over the frame's entities is a total. `sum_all` is the refusal code of `aggregate`
    with `group_by=["time_period"]` and `aggregation="sum"`. `roles` lists the entity
    roles in column order, `None` when an entry is outside the contract. `checked` is
    whether the engine ran its checks, so that `calls` and the sum codes are its
    verdicts; `None` when outside the contract, which reads as unchecked. Each field is
    read apart, so one outside the contract leaves the others as stated."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    version: Annotated[int | None, LineOnly] = None
    checked: Annotated[bool | None, LineOnly] = True
    periods: Annotated[MovePeriods, _line_only(MovePeriods())] = MovePeriods()
    units: Annotated[int | None, LineOnly] = None
    stat_vars: Annotated[int | None, LineOnly] = None
    facets_uniform: Annotated[bool | None, LineOnly] = None
    composed_unit: Annotated[bool | None, LineOnly] = None
    ordinal: Annotated[bool | None, LineOnly] = None
    dimensionless: Annotated[bool | None, LineOnly] = None
    additive_across_entities: Annotated[bool | None, LineOnly] = None
    sum_all: Annotated[str | None, _LineOnlyCode] = UNREAD_CODE
    roles: Annotated[tuple[MoveRole, ...] | None, LineOnly] = None
    calls: Annotated[tuple[StatedCall, ...], WrapValidator(_each_call)] = ()

    @property
    def stated_calls(self) -> tuple[StatedCall, ...]:
        """The calls the facts state: none for facts of the earlier form, which state no
        `version`, and none for unchecked facts."""
        if self.version is None or self.version < MOVE_FACTS_VERSION or self.checked is not True:
            return ()
        return self.calls
