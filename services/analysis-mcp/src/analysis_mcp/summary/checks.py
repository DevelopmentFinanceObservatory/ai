"""The per-verb parameter checks a bounded summary is read against."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Annotated, Any, Self

from common.apis.move_facts import LineOnly, MoveFacts
from common.materialisation.frame_ref import FrameRef
from dfo_analysis_engine.identity.execution_identity import ExecutionIdentity
from dfo_client_contract.analysis_summary import (
    BOUNDED_MEMBER,
    DETAIL_OMITTED_MEMBER,
    PAIRED,
    SUMMARY_TABLE,
    MalformedSummaryError,
    bound_result,
    check_wire_summary,
    envelope_kind,
    fit_summary,
    summary_kind,
)
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from analysis_mcp.summary.models import (
    CAPS,
    FACTS_BY_KIND,
    FACTS_BY_VERB,
    PARTITION_BY,
    Caps,
    DetailOmitted,
    ExclusionCount,
    Facts,
    RankFacts,
    ResultFacts,
    SummaryExclusion,
    SummaryTime,
    folded,
    refusal,
)
from analysis_mcp.summary.one_year import OneYearMembers
from analysis_mcp.summary.result import AnalysisWarning, StatVarsSummed, VerbResult

logger = logging.getLogger(__name__)


def _wire_summary(summary: Mapping[str, Any]) -> Mapping[str, Any]:
    """`summary` as served: a bounded summary as sent once spec-kit's checks pass it
    (`check_wire_summary`), a full one bounded and fitted by the shared rule
    (`bound_result`, `fit_summary`).

    Raises:
        pydantic.ValidationError: The summary fits no envelope, a bounded one breaks the
            rule, or a full one's result does not fit it.
    """
    try:
        if envelope_kind(summary) == "full":
            return fit_summary(bound_result(summary))
        check_wire_summary(summary)
    except MalformedSummaryError as exc:
        # The error's text is its loc and its message; the refusal places the loc.
        message = str(exc).removeprefix(f"{'/'.join(map(str, exc.loc))}: ")
        raise refusal(exc.loc, message, None, code=exc.code) from None
    return summary


def _validated_call(
    summary: Mapping[str, Any], *, kind: str, parameters: Facts, caps: Caps
) -> _Call:
    """`summary`'s bounded result and its checked `parameters`, read into the facts of
    its `kind`, each list folded with its count and its stamped cap (`folded`).

    Raises:
        pydantic.ValidationError: The result does not fit its kind's facts.
    """
    stated = summary.get(BOUNDED_MEMBER)
    result = (
        {**folded(stated, SUMMARY_TABLE[kind], caps), "caps": caps}
        if isinstance(stated, Mapping)
        else stated
    )
    partition_by = _ranked_within(parameters)
    return _CALL_BY_KIND[kind].model_validate(
        {"result": result, "parameters": parameters},
        context={PARTITION_BY: partition_by, CAPS: caps},
    )


def _parameters(summary: Mapping[str, Any], kind: str) -> Facts:
    """`summary`'s parameters checked against those its `kind`'s digest reads
    (`summary_kind`), checked before any cut reads them, an error placed under
    `parameters`.

    Raises:
        pydantic.ValidationError: They do not fit.
    """
    checked = _PARAMETERS_CALL_BY_KIND[kind].model_validate(
        {"parameters": summary.get("parameters", {})}
    )
    return checked.parameters


def _ranked_within(parameters: Facts) -> tuple[str, ...]:
    return parameters.partition_by if isinstance(parameters, RankParameters) else ()


class _Coverage(Facts):
    group: bool = False


class LeftOutParameter(Facts):
    """Members of `column` a sum left out, with what dfo-apis read each of `values` to
    cover: whether it is a group."""

    column: str
    values: tuple[str, ...]
    covered: dict[str, _Coverage] = Field(default_factory=dict)


class AggregateParameters(Facts):
    aggregation: str
    group_by: tuple[str, ...] = ()
    leave_out: tuple[LeftOutParameter, ...] = ()


class GrowthParameters(Facts):
    window_start: str
    window_end: str
    entity_by: tuple[str, ...] = ()


class RankParameters(Facts):
    rank_by: tuple[str, ...] = ()
    partition_by: tuple[str, ...] = ()


class FilterParameters(Facts):
    predicates: tuple[Any, ...] = ()


class PairedParameters(Facts):
    """The canonical `on` of a paired call: each `data`-side column to the other
    side's column holding the same entities."""

    on: dict[str, str] = Field(min_length=1)


class _NoParameters(Facts):
    pass


# The canonical op-spec parameters each kind's digest reads (`summary_kind`).
_PARAMETERS_BY_KIND: Mapping[str, type[Facts]] = {
    "aggregate": AggregateParameters,
    "growth": GrowthParameters,
    "rank": RankParameters,
    "filter": FilterParameters,
    PAIRED: PairedParameters,
}


class _Call(Facts):
    """The part of a summary checked against its verb's facts and parameters, so a
    field error is placed under `result` or `parameters`."""

    result: Any
    parameters: Any


class _ParametersCall(Facts):
    """A summary's parameters, checked against its verb's, so a field error is placed
    under `parameters`."""

    parameters: Any


_PARAMETERS_CALL_BY_KIND: Mapping[str, type[_ParametersCall]] = {
    kind: create_model(
        f"{facts.__name__}ParametersCall",
        __base__=_ParametersCall,
        parameters=(_PARAMETERS_BY_KIND.get(kind, _NoParameters), ...),
    )
    for kind, facts in FACTS_BY_KIND.items()
}

_CALL_BY_KIND: Mapping[str, type[_Call]] = {
    kind: create_model(
        f"{facts.__name__}Call",
        __base__=_Call,
        result=(facts, ...),
        parameters=(_PARAMETERS_BY_KIND.get(kind, _NoParameters), ...),
    )
    for kind, facts in FACTS_BY_KIND.items()
}


def _read(summary: Mapping[str, Any]) -> tuple[dict[str, Any], ResultFacts | None]:
    """`summary`'s bounded header, every member but its result, and its result's
    facts, `None` when the header states `detail_omitted` in their place.

    Raises:
        pydantic.ValidationError: The summary does not fit (`VerbSummary.parse`).
        KeyError: `summary` names a verb with no facts model.
    """
    verb = str(summary.get("verb"))
    if verb not in FACTS_BY_VERB:
        raise KeyError(verb)
    kind = summary_kind(summary)
    parameters = None if DETAIL_OMITTED_MEMBER in summary else _parameters(summary, kind)
    bounded = _wire_summary(summary)
    # Served caps are the rule's own (`check_wire_summary`).
    caps = Caps()
    header = {name: value for name, value in bounded.items() if name != BOUNDED_MEMBER}
    if DETAIL_OMITTED_MEMBER in bounded:
        return header, None
    assert parameters is not None  # a summary stating detail_omitted stays as sent
    call = _validated_call(bounded, kind=kind, parameters=parameters, caps=caps)
    return header, call.result


def result_facts(summary: Mapping[str, Any]) -> ResultFacts | None:
    """The facts of `summary`'s result, full or bounded, as `VerbSummary.parse` reads
    them, `None` past the byte ceiling. A summary need state only its `verb`,
    `parameters` and result for this.

    Raises:
        pydantic.ValidationError: The summary's result or parameters do not fit.
        KeyError: `summary` names a verb with no facts model.
    """
    return _read(summary)[1]


class ResolvedPeriod(BaseModel):
    """One relative period of a computed recipe and the literal it was filled
    with, as the answer's `resolved_periods` lists it."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    offset: int = Field(le=0)
    period: str


class RecomputedInput(BaseModel):
    """A derived input the runner computed again under the call's latest year:
    its pair, its top verb (`None` when its recipe names none), and the latest
    year it took alone."""

    model_config = ConfigDict(frozen=True)

    spec_id: str
    content_version: str
    verb: str | None
    latest: str


class Rolling(BaseModel):
    """The latest year a call's relative periods were filled from: `latest`,
    each relative period with its literal (`periods`, by offset), the derived
    inputs computed again under `latest` (`recomputed`), and those whose own
    latest year could not be read (`unconfirmed`)."""

    model_config = ConfigDict(frozen=True)

    latest: str
    periods: tuple[ResolvedPeriod, ...]
    recomputed: tuple[RecomputedInput, ...] = ()
    unconfirmed: tuple[FrameRef, ...] = ()


class VerbSummary(BaseModel):
    """A verb call's summary, from which its digest and its `VerbResult` are built.

    `result` is the verb's `*Facts`, `None` when the summary states `detail_omitted`
    in its place: its header alone, past the rule's byte ceiling. Such a header states
    the result's `warnings` beside it, and its minimal form states `warning_count`,
    `role_key_count` and `exclusion_counts` in place of what it leaves out.
    `role_keys`, `exclusions` and `time` are `None` when the summary does not state
    them, as a minimal header does not (`MINIMAL_HEADER_MEMBERS`): the frame's role
    keys, its exclusions and its time are then unknown, and `verb_result` states them
    as unknown. `derived` is the derived marker's detail (`analysis_mcp.frames.resolution.DerivedMarker`), `None` when
    the result carries none. `rolling` is the latest year the call's relative periods
    were filled from, which the answer states beside the summary, `None` for a call
    with none. `stat_vars_summed` is each dataset version the call read summed over
    its StatVars, which the answer also states beside the summary, and
    `answer_warnings` each warning the answer raises for the whole answer
    (`AnalysisWarning`), which `verb_result` states as `warnings`. `one_year_members` is
    what the answer states of the members behind each change with a figure in one of its
    two years, empty when it states none or does not say. `move_facts` is
    `None` when dfo-apis states none.
    """

    model_config = ConfigDict(extra="ignore", frozen=True, arbitrary_types_allowed=True)

    verb: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    spec_id: str
    content_version: str
    frame_content_version: str
    rows: int = Field(ge=0)
    role_keys: tuple[str, ...] | None = None
    stat_var_count: int = Field(ge=0)
    dropped_key_count: int = Field(default=0, ge=0)
    right_dropped_key_count: int = Field(default=0, ge=0)
    ranked_before_limit: int | None = Field(default=None, ge=0)
    exclusions: tuple[SummaryExclusion, ...] | None = None
    time: SummaryTime | None = None
    execution_identity: ExecutionIdentity
    derived: dict[str, Any] | None = None
    result: Any
    detail_omitted: DetailOmitted | None = None
    warnings: tuple[str, ...] = ()
    warning_count: int | None = Field(default=None, ge=0)
    role_key_count: int | None = Field(default=None, ge=0)
    exclusion_counts: tuple[ExclusionCount, ...] | None = None
    rolling: Rolling | None = None
    stat_vars_summed: tuple[StatVarsSummed, ...] = ()
    answer_warnings: tuple[AnalysisWarning, ...] = ()
    one_year_members: tuple[OneYearMembers, ...] = ()
    move_facts: Annotated[MoveFacts | None, LineOnly] = None

    @property
    def minimal_header(self) -> bool:
        """Whether the summary states its minimal header, the one form that states
        `warning_count`."""
        return self.warning_count is not None

    @model_validator(mode="after")
    def _counts_fit_the_result(self) -> Self:
        """A rank result's counts agree with `rows` (the ranks kept) and, where stated,
        `ranked_before_limit` (the ranks before the limit)."""
        if isinstance(self.result, RankFacts):
            if self.rows != self.result.kept_rank_count:
                raise ValueError("rows is not the result's kept_rank_count")
            before = self.ranked_before_limit
            if before is not None and before != self.result.entity_ranks.count:
                raise ValueError("ranked_before_limit is not the result's entity_rank_count")
        return self

    @classmethod
    def parse(cls, summary: Mapping[str, Any]) -> VerbSummary:
        """`summary`, full or bounded, read into typed facts.

        Raises:
            pydantic.ValidationError: `summary` is not a verb summary of a verb
                these tools call, its `result` does not fit the shared bound, or
                its bounded result or `parameters` do not fit its verb's facts or
                the parameters its digest reads.
            KeyError: `summary` names a verb with no facts model.
        """
        header, result = _read(summary)
        return cls.model_validate({**header, "result": result})

    def verb_result(self) -> VerbResult:
        """The `VerbResult` a tool returns as `structuredContent`, `None` for each of
        `role_keys`, `exclusions` and `time` the summary does not state. An exclusion
        whose reason or side the declared output schema does not hold is left out of it
        and logged; the digest still names it."""
        undeclared = [exclusion for exclusion in self.exclusions or () if not exclusion.declared()]
        for exclusion in undeclared:
            logger.warning(
                "dfo-apis stated exclusion reason %r, side %r, which VerbResult does not "
                "declare; it is left out of structuredContent",
                exclusion.reason,
                exclusion.side,
            )
        fields = self.model_dump(include=set(VerbResult.model_fields), mode="json")
        fields["warnings"] = [warning.model_dump(mode="json") for warning in self.answer_warnings]
        fields["exclusions"] = (
            None
            if self.exclusions is None
            else [
                exclusion.model_dump(mode="json")
                for exclusion in self.exclusions
                if exclusion.declared()
            ]
        )
        return VerbResult.model_validate(fields)
