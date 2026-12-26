"""What every verb tool returns as `structuredContent`: `VerbResult`, its
declared JSON Schema, and each verb's declared implementation version.

`server._register` passes `output_schema=VERB_OUTPUT_SCHEMA` and
`version=IMPLEMENTATION_VERSIONS[wire_name]` to `mcp.tool(...)` at each
verb's registration site. `-> ToolResult` stays the return annotation --
`fastmcp` suppresses schema derivation for it on purpose -- so the schema
is declared here, explicitly, from `VerbResult` itself, and
`analysis_mcp.runner.pipeline.run_on_runner` builds the returned `structured_content` from a
real `VerbResult` (`summary.VerbSummary.verb_result`) via
`model_dump(mode="json")`, so the two can never drift apart. A refusal builds its own payload (`data_mcp.refusals.refusal.to_tool_result`)
and never goes through `VerbResult` -- the MCP client validates
`structuredContent` against `outputSchema` on success only, so an output
schema is declared safely for refusals too.

The analysis runner states every field, `role_keys` and `stat_var_count`
included, and `dropped_key_count` and `right_dropped_key_count`, the keys a
verb left out of its frame, which the frame cannot state.

Every verb declares version "1" until the toolkit's first release. Until
then a deploy ships the harness's capability pins and the servers together,
so no plan compiled against an earlier version outlives the deploy that
changes a verb.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from dfo_analysis_engine.artifact import Exclusion, Time
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Mapping


class StatVarsSummed(BaseModel):
    """A dataset version a call read summed over its StatVars: its pair and how many
    StatVars with data the sum added, as dfo-apis' analysis answer states it."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    spec_id: str
    content_version: str
    count: int = Field(ge=1)


class OneYearSeries(BaseModel):
    """The series of a member a warning names as having no figure for the year
    `missing`: the entity it holds in each role column of `entities`."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    entities: dict[str, str]
    missing: str


class AnalysisWarning(BaseModel):
    """A warning dfo-apis' analysis answer raises for the whole answer, from the
    Datasets warning catalogue: its `code`, `severity` and `message`. The answer
    raises it whichever step of the tree it holds for, an input root and an inner
    step included. `reporters_summed` says a value adds the rows of two or more
    reporting organisations whose accounts may overlap. A code this service does
    not name is kept as dfo-apis states it, since the catalogue grows.
    `one_year_members` is this service's own (`analysis_mcp.digest.one_year`), and names
    its members' `series`, left out where there are none."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    code: str
    severity: str
    message: str
    series: tuple[OneYearSeries, ...] = Field(default=(), exclude_if=lambda series: not series)


class VerbResult(BaseModel):
    """What every verb tool returns as `structuredContent`.

    - `spec_id`/`content_version`: the `{spec_id, content_version}` pair the
      next chained call's own `frame_ref` binds to.
    - `frame_content_version`: the stored output frame's own frame-grammar `cv_`.
    - `rows`: the stored frame's own row count, including 0. Named `rows` to
      match `Exclusion.rows` and data-mcp's `Manifest.rows` -- one name for
      the same concept across both servers.
    - `role_keys`: the frame's own role columns, sorted as `Frame.build` sorts
      them -- `()` for a keyless verb output, and `None` when the result
      does not state them: a result too large to state is cut to its
      identity and counts, and its role keys are then unknown.
    - `stat_var_count`: distinct `stat_var`s the frame carries; 0 when
      `rows` is 0.
    - `dropped_key_count`: how many keys of the first input (`frame_ref`)
      the result holds no row for. For a keyed `quotient_of` or `share_of`,
      the numerator keys with no denominator group, those sharing no period
      with their group, and for `quotient_of` also those whose every
      matched cell has a zero denominator. For a `join` on role columns,
      the left side's entities that matched in no period. For a `compare`
      or `sum_of` with `on`, the left side's members with no partner or no
      period both sides report. 0 for an un-keyed call and for every other
      verb.
    - `right_dropped_key_count`: how many of a `join`'s right-side
      (`right_frame_ref`) entities matched in no period, or of a paired
      `compare`'s or `sum_of`'s right-side members with no partner or no
      shared period. 0 for a join on `time_period` alone, for a `compare`
      or `sum_of` without `on`, and for every other verb.
    - `ranked_before_limit`: how many entries a `rank` call with a `limit`
      ranked before the limit cut them to `rows`: entities, or entity
      periods with `per_period`. `None` for a call with no `limit` and for
      every other verb.
    - `exclusions`/`time`: as `Trace` carries them, each `None` when the
      result does not state it, as one cut to its identity and counts does
      not.
    - `stat_vars_summed`: each dataset version the call read summed over
      more than one StatVar, with how many it summed. Empty when the call
      summed none.
    - `warnings`: each warning dfo-apis raised for the whole answer
      (`AnalysisWarning`), whichever step it holds for, after this service's
      own `one_year_members`. Empty when there is none.
    """

    model_config = ConfigDict(extra="forbid")

    spec_id: str
    content_version: str
    frame_content_version: str
    rows: int = Field(ge=0)
    role_keys: tuple[str, ...] | None
    stat_var_count: int = Field(ge=0)
    dropped_key_count: int = Field(default=0, ge=0)
    right_dropped_key_count: int = Field(default=0, ge=0)
    ranked_before_limit: int | None = Field(default=None, ge=0)
    exclusions: tuple[Exclusion, ...] | None
    time: Time | None
    stat_vars_summed: tuple[StatVarsSummed, ...] = ()
    warnings: tuple[AnalysisWarning, ...] = ()


VERB_OUTPUT_SCHEMA: dict[str, Any] = VerbResult.model_json_schema(mode="serialization")

IMPLEMENTATION_VERSIONS: Mapping[str, str] = {
    "aggregate": "1",
    "compare": "1",
    "growth": "1",
    "rank": "1",
    "share_of": "1",
    "join": "1",
    "filter": "1",
    "sum_of": "1",
    "quotient_of": "1",
}
