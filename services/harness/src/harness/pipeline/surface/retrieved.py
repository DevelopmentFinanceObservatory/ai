"""`Retrieved`, what a successful `get_data` call returns, read as one typed value.

`get_data` reads a dataset's latest version through dfo-apis' `/v2` version routes
(`data_mcp.get_data.version_path.read_stored_version`), and its structured result holds
the version's facts as `version`, the pair the frame is held under as `frame_ref`, the
frame's `role_keys` and `stat_var_count`, and `entity_labels`. Every harness reader of a
retrieval reads it through `parse_retrieved`:

- the columns the frame names, each with its flow axis, come from `version.dimensions`;
- the dataset the version belongs to is `version.dataset.id`, which the evidence check
  compares with the approved dataset id;
- the date the data was retrieved is `version.data_built_at` (`Retrieved.data_date`);
- the citation is `version.citation`, and the sources behind it are `version.trace.sources`;
- the calculation the version was built by, where it is one, is `derived`. A derived version's
  facts state no citation or dimensions, so the result's `derived` states them, from the
  version of the dataset it was made from, and `Retrieved` reads them as the version's own.

A body of any other shape is not a `Retrieved`, and `parse_retrieved` refuses it. A card's
stored lineage holds version results once its conversation loads: the load converts each
version 1 mint manifest it stored (`harness.turn.conversation.store.convert`). A version
result stored while a version named its dataset by a bare id is restated
(`with_dataset_ref`) wherever a stored lineage decodes, so `parse_retrieved` reads one
shape.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from typing import Any

from common.apis.definition_roles import word_of
from common.apis.held_back import held_back_runs_of
from common.materialisation.frame_ref import FrameRef
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class RetrievedError(ValueError):
    """A `get_data` result that is not a version result."""


class _Read(BaseModel):
    """A part of the version facts: frozen, and blind to members it does not name, since
    the facts carry more than the harness reads."""

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)


class RetrievedDimension(_Read):
    """One dimension a version names (`dimensions[]`): the frame column `name`, the flow
    `axis` it sits on (`origin` or `destination`, `None` off a flow), the `count` of its
    distinct values, `None` where unstated, and the `noun` a role's places are called by,
    `{singular, plural}`. `noun` is kept as served:
    `harness.cards.units.card.role_nouns` reads the forms it states and passes over
    anything else."""

    name: str
    axis: str | None = None
    count: int | None = None
    noun: object = None


class RetrievedCitation(_Read):
    """One cited source of a version (`citation[]`): its name, processing level, licence
    and publisher's page, each where stated."""

    source: str | None = None
    level: str | None = None
    licence: str | None = None
    url: str | None = None


class RetrievedSource(_Read):
    """One source a version was built from (`trace.sources[]`): its node id, its
    revision and how that revision was known."""

    source: str
    revision: str | None = None
    known_by: str | None = None


class RetrievedTrace(_Read):
    """The part of a version's `trace` the harness reads: the sources it was built from."""

    sources: tuple[RetrievedSource, ...] = ()


class RetrievedCoverage(_Read):
    """A version's `coverage`: its rows, series, first and last calendar years, and the
    runs of partial or projected years its sources hold back or served
    (`held_back_runs`, read with `common.apis.held_back.held_back_runs_of`)."""

    rows: int = 0
    series: int | None = None
    start: int | None = Field(default=None, alias="from")
    end: int | None = Field(default=None, alias="to")
    held_back_runs: tuple[dict[str, Any], ...] = ()


class RetrievedDataset(_Read):
    """The dataset a version belongs to, as its facts name it (`DatasetRef`)."""

    id: str


class RetrievedVersion(_Read):
    """The facts of the version `get_data` read (`VersionFacts` in dfo-apis' `/v2`
    contract), as far as the harness reads them. `inputs` names the version of each input
    of a calculation, and is empty for a stored dataset. `data_built_at` is the oldest build
    time of the stored data the version rests on, `None` where dfo-apis states none."""

    id: str
    dataset: RetrievedDataset
    built_at: datetime
    data_built_at: datetime | None = None
    inputs: Mapping[str, str] = Field(default_factory=dict)
    sentence: str | None = None
    coverage: RetrievedCoverage = RetrievedCoverage()
    series_total: int | None = None
    citation: tuple[RetrievedCitation, ...] = ()
    dimensions: tuple[RetrievedDimension, ...] = ()
    trace: RetrievedTrace = RetrievedTrace()
    warnings: tuple[Mapping[str, Any], ...] = ()


# The members of the `aggregate` step that `get_data` posts for a sum or a breakdown. Any other member changes what
# the step computes.
_SUM_MEMBERS = frozenset({"as", "op", "operation", "input", "by", "allow_sparse"})


class RetrievedInput(_Read):
    """One dataset a calculation reads (`derived.inputs[]`)."""

    dataset_id: str


class SummedDataset(_Read):
    """A dataset added up by one step: its id, the roles the sum keeps apart (`by`), and
    each code system it is broken down by with the level its codes roll up to
    (`breakdowns`). A sum that keeps nothing apart names `period` in `by`. `added_up` counts
    the members the sum adds up on each role outside `by`, by the role's word, for the roles
    whose count the result states."""

    spec_id: str
    by: frozenset[str]
    breakdowns: frozenset[tuple[str, int]] = frozenset()
    added_up: Mapping[str, int] = Field(default_factory=dict)


class RetrievedCalculation(_Read):
    """The calculation a version was built by (`derived`): the datasets it reads, the steps
    its stored definition states, and the roles of the dataset a sum does not keep apart
    (`added_up`). A result that states no steps shows no operation."""

    inputs: tuple[RetrievedInput, ...] = ()
    steps: tuple[Mapping[str, Any], ...] = ()
    added_up: tuple[RetrievedDimension, ...] = ()

    @property
    def summed(self) -> SummedDataset | None:
        """The one dataset this calculation adds up, whole or within each code of a
        breakdown, as `get_data` asks for a sum and for a `breakdown`. `None` for any other
        calculation: one with several inputs or steps, another operation, or a step with a
        member neither states, such as a filter or a period."""
        if len(self.inputs) != 1 or len(self.steps) != 1:
            return None
        (source,), (step,) = self.inputs, self.steps
        by = step.get("by")
        if (
            (step.get("op"), step.get("operation")) != ("aggregate", "sum")
            or not step.keys() <= _SUM_MEMBERS
            or not isinstance(by, list | tuple)
        ):
            return None
        roles: set[str] = set()
        breakdowns: set[tuple[str, int]] = set()
        for column in by:
            match column:
                case str():
                    roles.add(column)
                case {"role": str(system), "level": int(level), **rest} if not rest:
                    breakdowns.add((system, level))
                case _:
                    return None
        return SummedDataset(
            spec_id=source.dataset_id,
            by=frozenset(roles),
            breakdowns=frozenset(breakdowns),
            added_up={
                word_of(role.name): role.count for role in self.added_up if role.count is not None
            },
        )


class Retrieved(_Read):
    """A successful `get_data` result: the version it read, the pair its frame is held
    under, the frame's role keys and distinct StatVar count, the label of each place the
    retrieval named (`entity_labels`, by ref), the calculation the version was built by
    (`derived`), `None` for a stored dataset read as it stands, and why a breakdown asked for
    has one group (`breakdown_note`), `None` for any other result."""

    version: RetrievedVersion
    frame_ref: FrameRef
    role_keys: tuple[str, ...]
    stat_var_count: int
    entity_labels: Mapping[str, str] = Field(default_factory=dict)
    derived: RetrievedCalculation | None = None
    breakdown_note: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _described_by_its_source(cls, body: Any) -> Any:
        """`body` with the citation and dimensions its `derived` states on its version,
        where the version's facts state none."""
        if not isinstance(body, Mapping):
            return body
        version, derived = body.get("version"), body.get("derived")
        if not isinstance(version, Mapping) or not isinstance(derived, Mapping):
            return body
        stated = {
            key: derived[key]
            for key in ("citation", "dimensions")
            if derived.get(key) and not version.get(key)
        }
        return {**body, "version": {**version, **stated}}

    @property
    def data_date(self) -> date | None:
        """The day the data was retrieved: that of the oldest stored data the version rests
        on. A stored dataset that states none is as old as its version. `None` for a
        calculation that states none, whose own `built_at` is the day it was run."""
        version = self.version
        built = version.data_built_at or (None if version.inputs else version.built_at)
        return None if built is None else built.date()

    @property
    def version_ref(self) -> FrameRef:
        """The pair dfo-apis serves the version under: its dataset and version ids. The
        frame is held under another pair when it carries the places' types
        (`frame_ref`, `common.materialisation.frame_name.frame_ref_for`)."""
        return FrameRef(spec_id=self.version.dataset.id, content_version=self.version.id)

    @property
    def place_types(self) -> bool:
        """Whether the frame carries the places' types, which holds it under a pair of its
        own (`version_ref`)."""
        return self.frame_ref != self.version_ref

    @property
    def axis_by_column(self) -> dict[str, str | None]:
        """Each dimension's column name with its flow axis."""
        return {dimension.name: dimension.axis for dimension in self.version.dimensions}

    @property
    def citation_text(self) -> str:
        """The version's cited sources by name, in order, joined with "; "."""
        return "; ".join(cited.source for cited in self.version.citation if cited.source)


def parse_retrieved(structured_content: Mapping[str, object]) -> Retrieved:
    """Read `get_data`'s structured result as the `Retrieved` it is.

    Raises:
        RetrievedError: If the content is not a version result.
    """
    try:
        return Retrieved.model_validate(dict(structured_content))
    except ValidationError as exc:
        raise RetrievedError(f"the result is not a version result: {exc}") from exc


def with_dataset_ref(stored: Mapping[str, Any]) -> dict[str, Any]:
    """`stored`, a lineage's stored `get_data` result, with its `version.dataset` as the
    reference dfo-apis serves (`{"id": ...}`) where it holds the bare id a version once
    named its dataset by. Any other body is as it was."""
    version = stored.get("version")
    if not isinstance(version, Mapping) or not isinstance(dataset := version.get("dataset"), str):
        return dict(stored)
    return {**stored, "version": {**version, "dataset": {"id": dataset}}}


def held_coverage(structured_content: Mapping[str, object]) -> dict[str, Any]:
    """The coverage block `common.reading.held_note` reads, for the version the `get_data`
    result `structured_content` read: its first and last years as `window` and the runs
    its `coverage.held_back_runs` states as `held_back`. Empty for a body that is not a
    version result."""
    try:
        coverage = parse_retrieved(structured_content).version.coverage
    except RetrievedError:
        return {}
    window = {
        key: year
        for key, year in (("start_year", coverage.start), ("end_year", coverage.end))
        if year is not None
    }
    runs = held_back_runs_of({"held_back_runs": list(coverage.held_back_runs)})
    return {
        **({"window": window} if window else {}),
        **({"held_back": [run.model_dump(mode="json") for run in runs]} if runs else {}),
    }


def is_version_result(structured_content: Mapping[str, object]) -> bool:
    """Whether `structured_content` is a version result (`parse_retrieved` reads it)."""
    try:
        parse_retrieved(structured_content)
    except RetrievedError:
        return False
    return True
