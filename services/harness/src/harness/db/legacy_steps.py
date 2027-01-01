"""Stored plans, submissions and run records rewritten to name each step's op by its bare name.

A step stored in the legacy shape names its tool as `{"server", "name"}`; the op
shape names it as `"op": name`. The `migrate_*` functions rewrite JSON in either
shape to the op shape and leave everything else as stored. `migrate_step` is the
one rule for a step, and plans and submissions go through it. A run record's
outcome names its steps' tools in three holders, which take the same op.

Each legacy tool becomes the op of the same name, and a step keeps its pins.
`_LEGACY_SERVERS` is the frozen record of the tools a legacy step could name and
the server each ran on; a step naming another tool, or a known tool on another
server, is refused.

`legacy_revision`, `legacy_key` and `legacy_digest` recompute, from legacy rows,
the plan revision, run key and submission digest they were stored under, so a
rewrite can check a row before changing it. Each hashes the stored JSON as
stored, under the rules its writer hashed by, and validates nothing, since a
model's validators can rewrite what they read.

Stored JSON is read against the shapes frozen in this module (`_SHAPES`, `_TAGS`,
`_WHEN_SET`, `_HISTORICAL_DEFAULTS` and `_REQUIRED`) and never against a live
model, so a later change to a model leaves what a stored row reads as unchanged.

Every function is pure and offline. A value neither shape reads raises
`UnreadablePlanError`, which names the field path and an `UnreadableCode`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Final, override

from common.canonical import canonical_digest
from pydantic import JsonValue

# Every tool a legacy step or run record could name, with the server it ran on.
_LEGACY_SERVERS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "search": "data-mcp",
        "describe": "data-mcp",
        "resolve_definition": "data-mcp",
        "get_data": "data-mcp",
        "aggregate": "analysis-mcp",
        "growth": "analysis-mcp",
        "compare": "analysis-mcp",
        "rank": "analysis-mcp",
        "share_of": "analysis-mcp",
        "quotient_of": "analysis-mcp",
        "join": "analysis-mcp",
        "filter": "analysis-mcp",
        "sum_of": "analysis-mcp",
        "resolve_anchor": "analysis-mcp",
    }
)

# The plan fields `harness.plan.model.plan.plan_revision` leaves out of a revision.
_UNREVISED: Final = frozenset({"status", "approved_revision", "approved_at"})

# --- the stored shapes, frozen -----------------------------------------------------
#
# Stored history is read against these tables alone, never against a live model, so
# a later change to a model leaves what a stored row reads as unchanged. Each table
# only grows.


def _fields(plain: str, /, **nested: str) -> Mapping[str, str | None]:
    """A model's declared fields: those in `plain` hold no model, and each in `nested`
    holds the models its shape names (`_SHAPES`)."""
    return MappingProxyType({**dict.fromkeys(plain.split()), **nested})


# Every model a stored plan, submission or run record holds, by name, with each
# field it declares. A field holding models names them by its shape: `A|B` for an
# object dumped from one of the models, `[A|B]` for a list of them, `{A|B}` for a
# mapping to them, and `{[A]}` for a mapping to lists of them.
_SHAPES: Final[Mapping[str, Mapping[str, str | None]]] = MappingProxyType(
    {
        "Plan": _fields(
            "question answer_mode asks dropped_asks asks_across_years named_years projection_asked version previous_version status approved_revision approved_at",
            decisions="[Decision]",
            evidence_requirements="[DatasetRequirement|AggregateRequirement|GrowthRequirement|ComparisonRequirement|SumOfRequirement|RankRequirement|ShareOfRequirement|QuotientRequirement|JoinRequirement|FilterRequirement]",
            declined="[Decline]",
            answered="[AskAnswer]",
            first_served="[ServedYears]",
            ask_breakdowns="[AskBreakdown]",
            period_licences="[PeriodLicence]",
            rolling_copies="[RollingCopy]",
            party_copies="[PartyTotalsCopy]",
            share_copies="[ShareCopy]",
            money_shares="[MoneyShare]",
            first_years="[FirstYear]",
            whole_sums="[WholeSum]",
            scope_words="ScopeWords",
            translation="Translation",
            workflow="Workflow",
        ),
        "Submission": _fields("revision", workflow="Workflow", requirements="[DatasetRequirement]"),
        "RunRecord": _fields(
            "run_id idempotency_key submission_digest status admitted_at outcome resumes delivered undelivered list_lines",
            authorisation="PlanApproval|RequestAuthorisation",
            attempts="[StepAttempt]",
            manifest="InputManifest",
            results="[TerminalResult]",
            pending="PendingHold",
            failure="RunFailure",
            stat_vars_summed="{[SummedRead]}",
            warnings="{[AnalysisWarning]}",
        ),
        "Accepted": _fields(
            "kind revision run_id",
            evidence="[EvidenceRecord]",
            steps="[StepRecord]",
            results="{FrameRef}",
            anchors="[AnchorResult]",
        ),
        "MethodChoiceNeeded": _fields(
            "kind revision run_id step_id code candidates",
            tool="ToolId",
            refusal="ToolFailure",
            completed="[StepRecord]",
            evidence="[EvidenceRecord]",
            answers="{FrameRef}",
            anchors="[AnchorResult]",
            also_stopped="[MethodChoiceNeeded|Refused|RediscoveryNeeded]",
        ),
        "Refused": _fields(
            "kind revision run_id refusal detail retryable step_id requirement_id spec_id",
            payload="ToolFailure",
            issues="[EvidenceIssue]",
            completed="[StepRecord]",
            evidence="[EvidenceRecord]",
            answers="{FrameRef}",
            anchors="[AnchorResult]",
            also_stopped="[MethodChoiceNeeded|Refused|RediscoveryNeeded]",
        ),
        "RediscoveryNeeded": _fields(
            "kind revision run_id step_id requirement_id spec_id",
            tool="ToolId",
            refusal="ToolFailure",
            completed="[StepRecord]",
            evidence="[EvidenceRecord]",
            answers="{FrameRef}",
            anchors="[AnchorResult]",
            also_stopped="[MethodChoiceNeeded|Refused|RediscoveryNeeded]",
        ),
        "Decision": _fields(
            "slot description options chosen resolved_by rationale caveat",
            fixes="DecisionFixes",
            scope="DecisionScope",
        ),
        "DatasetRequirement": _fields(
            "kind id decision_ids measure across period_end_open period_latest frequency source source_ref source_exclude source_code source_spec_id stat_vars scope_options",
            entities="[Entity]",
            period="Period",
            unit="Unit",
            search_unit="SearchUnit",
            coverage="Coverage",
            breakdown="Breakdown",
            whole_of="WholeOf",
        ),
        "AggregateRequirement": _fields(
            "kind id decision_ids input_id reduction group_by by", without="[LeftOut]"
        ),
        "GrowthRequirement": _fields(
            "kind id decision_ids input_id window_start window_end change", rolling="RollingWindow"
        ),
        "ComparisonRequirement": _fields(
            "kind id decision_ids", minuend="RequirementSide", subtrahend="RequirementSide"
        ),
        "SumOfRequirement": _fields(
            "kind id decision_ids", left="RequirementSide", right="RequirementSide"
        ),
        "RankRequirement": _fields(
            "kind id decision_ids input_id direction among axis reduction window_start window_end per_period limit",
            rolling="RollingWindow",
        ),
        "ShareOfRequirement": _fields(
            "kind id decision_ids axis denominator_scope denominator_axis over",
            numerator="RequirementSide",
            denominator="RequirementSide",
        ),
        "QuotientRequirement": _fields(
            "kind id decision_ids axis denominator_axis over",
            numerator="RequirementSide",
            denominator="RequirementSide",
        ),
        "JoinRequirement": _fields("kind id decision_ids left_id right_id"),
        "FilterRequirement": _fields(
            "kind id decision_ids input_id",
            predicates="[ValueThreshold|PeriodThreshold|PeriodIn|EntityIn|MemberIn|PlaceLevel]",
        ),
        "Decline": _fields("ask code ask_ref"),
        "AskAnswer": _fields("ask outputs"),
        "ServedYears": _fields("ask", periods="[Period]"),
        "AskBreakdown": _fields("ask by over"),
        "PeriodLicence": _fields("step_id step_kind reduction"),
        "RollingCopy": _fields("copy_id origin_id"),
        "PartyTotalsCopy": _fields("copy_id origin_id"),
        "ShareCopy": _fields("copy_id origin_id"),
        "MoneyShare": _fields("requirement_id in_current"),
        "FirstYear": _fields("requirement_id year"),
        "WholeSum": _fields("whole_id sum_id"),
        "ScopeWords": _fields("mentions summing total"),
        "Translation": _fields(
            "terminal",
            operations="[RetrieveOperation|AggregateOperation|GrowthOperation|CompareOperation|SumOfOperation|RankOperation|ShareOfOperation|QuotientOfOperation|JoinOperation|FilterOperation]",
        ),
        "Workflow": _fields(
            "terminal_steps",
            steps="[WorkflowStep]",
            sources="[SelectedSource]",
            evidence_bindings="[EvidenceBinding]",
            warnings="[EvidenceIssue]",
        ),
        "PlanApproval": _fields(
            "kind expires_at plan_version approved_revision approver at",
            source_policy="SourcePolicy",
        ),
        "RequestAuthorisation": _fields(
            "kind expires_at task recipe_id recipe_revision graph_digest limits parameter_origins at",
            source_policy="SourcePolicy",
        ),
        "StepAttempt": _fields("step_id tool attempt at"),
        "InputManifest": _fields("sealed_at", entries="[ManifestEntry]"),
        "TerminalResult": _fields("publication replay_key", frame="ResultFrame"),
        "PendingHold": _fields("code reason retry_after_s"),
        "RunFailure": _fields("code reason"),
        "SummedRead": _fields("spec_id content_version count"),
        "AnalysisWarning": _fields("code severity message", changes="[OneYearChange]"),
        "OneYearChange": _fields(
            "window_start window_end entity change unpublished",
            frame="FrameRef",
            roles="[OneYearRole]",
        ),
        "OneYearRole": _fields(
            "role nouns set_aside", missing="[OneYearMissing]", entities="OneYearEntities"
        ),
        "OneYearMissing": _fields("year others", members="[OneYearMember]"),
        "OneYearMember": _fields("name amount"),
        "OneYearEntities": _fields(
            "count at_least of nouns names in_result share_of_change share_of_start"
        ),
        "EvidenceRecord": _fields(
            "requirement_id step_id spec_id stat_vars citation",
            frame_ref="FrameRef",
            window="Period",
            gaps="[EvidenceIssue]",
        ),
        "StepRecord": _fields(
            "step_id attempts digest row_count role_keys stat_var_count dropped_key_count right_dropped_key_count ranked_before_limit list_lines",
            tool="ToolId",
            frame_ref="FrameRef",
            manifest_ref="FrameRef",
            stat_vars_summed="[SummedRead]",
            warnings="[AnalysisWarning]",
        ),
        "FrameRef": _fields("spec_id content_version"),
        "AnchorResult": _fields(
            "anchor_key period steps roots populations", left_out="[LeftOutSeries]"
        ),
        "ToolId": _fields("server name"),
        "ToolFailure": _fields("code message retry_mode fix"),
        "EvidenceIssue": _fields(
            "code severity requirement_id detail found required stat_var magnitude",
            entities="[SeriesEntity]",
        ),
        "DecisionFixes": _fields(
            "across measure source_spec_id stat_vars reduction group_by window_start window_end direction among axis denominator_scope change per_period limit prices",
            period="Period",
            unit="Unit",
            entities="[Entity]",
            predicates="[ValueThreshold|PeriodThreshold|PeriodIn|EntityIn|MemberIn|PlaceLevel]",
        ),
        "DecisionScope": _fields("choice_id axis provenance line", options="[ScopeOptionState]"),
        "Entity": _fields("name role members dcid"),
        "Period": _fields("start end"),
        "Unit": _fields("currency prices base_year"),
        "SearchUnit": _fields("currency prices base_year"),
        "Coverage": _fields("on_missing"),
        "Breakdown": _fields("dimension level"),
        "WholeOf": _fields("part axis"),
        "RollingWindow": _fields("", window_start="RelativePeriod", window_end="RelativePeriod"),
        "RequirementSide": _fields("input_id entity"),
        "ValueThreshold": _fields("kind op value"),
        "PeriodThreshold": _fields("kind op year", rolling="RelativePeriod"),
        "PeriodIn": _fields("kind years"),
        "EntityIn": _fields("kind names role"),
        "MemberIn": _fields("kind", members="[LeftOut]"),
        "PlaceLevel": _fields("kind level role strict"),
        "LeftOut": _fields("name role dcid"),
        "RetrieveOperation": _fields("kind id requirement_id spec_id"),
        "AggregateOperation": _fields(
            "kind id requirement_id input reduction group_by by", without="[LeftOut]"
        ),
        "GrowthOperation": _fields(
            "kind id requirement_id input window_start window_end change", rolling="RollingWindow"
        ),
        "CompareOperation": _fields("kind id requirement_id", left="Side", right="Side"),
        "SumOfOperation": _fields("kind id requirement_id", left="Side", right="Side"),
        "RankOperation": _fields(
            "kind id requirement_id input direction among axis reduction window_start window_end per_period limit",
            rolling="RollingWindow",
        ),
        "ShareOfOperation": _fields(
            "kind id requirement_id axis denominator_scope denominator_axis",
            numerator="Side",
            denominator="Side",
        ),
        "QuotientOfOperation": _fields(
            "kind id requirement_id axis denominator_axis", numerator="Side", denominator="Side"
        ),
        "JoinOperation": _fields("kind id requirement_id left right"),
        "FilterOperation": _fields(
            "kind id requirement_id input",
            predicates="[ValueThreshold|PeriodThreshold|PeriodIn|EntityIn|MemberIn|PlaceLevel]",
        ),
        "WorkflowStep": _fields(
            "id operation_id args implementation_version input_schema_hash output_schema_hash expected_role_keys",
            tool="ToolId",
            bindings="{Binding}",
        ),
        "SelectedSource": _fields(
            "spec_id sentence searched_as confidence has_data measure_label concept_label published_tables stat_var_member_count stat_var_member_count_exact served_count sums_components splices_components shape_member_count shape_member_digest entity_refs code_paths leaf_codes provider_counted unit_ref unit_label unit_per_series provenance_ref provenance_label provenance_account exact_codes coverage_kind identity definition slot_codes stat_var_reading stat_var_reading_set_by",
            elected_measure="ElectedMeasure",
            entities="[ResolvedEntity]",
            groups="[ResolvedGroup]",
            left_out_nodes="[LeftOutNode]",
            bound_refs="[BoundEntity]",
            open_entity_axes="[OpenEntityAxis]",
            resolved_sources="[ResolvedSourceMention]",
            coverage_window="Period",
            open_axes="[OpenAxis]",
            unit_in_force="UnitInForce",
        ),
        "EvidenceBinding": _fields("requirement_id step_id spec_id"),
        "SourcePolicy": _fields("sources version_policy"),
        "ManifestEntry": _fields("spec_id content_version"),
        "ResultFrame": _fields("spec_id content_version"),
        "LeftOutSeries": _fields("root coordinates"),
        "SeriesEntity": _fields("role ref label"),
        "ScopeOptionState": _fields("option_id status years code"),
        "RelativePeriod": _fields("anchor offset"),
        "Side": _fields("input entity"),
        "Binding": _fields("from_step output"),
        "ElectedMeasure": _fields("label", alternatives="[MeasureAlternative]"),
        "ResolvedEntity": _fields("role ref label"),
        "LeftOutNode": _fields("name role ref group members near label"),
        "ResolvedGroup": _fields(
            "role label ref group_id total whole_of side_classes members outside inside left_out sum_differs holds_multilaterals"
        ),
        "BoundEntity": _fields("identity text role refs"),
        "OpenEntityAxis": _fields("column member_count"),
        "ResolvedSourceMention": _fields("text ref polarity"),
        "OpenAxis": _fields("property summable bound"),
        "MeasureAlternative": _fields("spec_id label axis identity"),
        "UnitInForce": _fields("currency prices base_year"),
    }
)

# The `Literal` fields of each model that shares a field with another model, with
# the values each may hold; they tell the models of a union apart.
_TAGS: Final[Mapping[str, Mapping[str, tuple[JsonValue, ...]]]] = MappingProxyType(
    {
        "Accepted": {"kind": ("accepted",)},
        "MethodChoiceNeeded": {"kind": ("method_choice_needed",)},
        "Refused": {"kind": ("refused",)},
        "RediscoveryNeeded": {"kind": ("rediscovery_needed",)},
        "DatasetRequirement": {"kind": ("dataset",), "frequency": ("annual",)},
        "AggregateRequirement": {"kind": ("aggregate",)},
        "GrowthRequirement": {"kind": ("growth",)},
        "ComparisonRequirement": {"kind": ("comparison",)},
        "SumOfRequirement": {"kind": ("sum_of",)},
        "RankRequirement": {"kind": ("rank",)},
        "ShareOfRequirement": {"kind": ("share_of",)},
        "QuotientRequirement": {"kind": ("quotient_of",)},
        "JoinRequirement": {"kind": ("join",)},
        "FilterRequirement": {"kind": ("filter",)},
        "PlanApproval": {"kind": ("plan_approval",)},
        "RequestAuthorisation": {"kind": ("request",)},
        "ValueThreshold": {
            "kind": ("value_threshold",),
            "op": ("gt", "gte", "lt", "lte", "eq", "ne"),
        },
        "PeriodThreshold": {
            "kind": ("period_threshold",),
            "op": ("gt", "gte", "lt", "lte", "eq", "ne"),
        },
        "PeriodIn": {"kind": ("period_in",)},
        "EntityIn": {"kind": ("entity_in",)},
        "MemberIn": {"kind": ("member_in",)},
        "PlaceLevel": {"kind": ("place_level",)},
        "RetrieveOperation": {"kind": ("retrieve",)},
        "AggregateOperation": {"kind": ("aggregate",)},
        "GrowthOperation": {"kind": ("growth",)},
        "CompareOperation": {"kind": ("compare",)},
        "SumOfOperation": {"kind": ("sum_of",)},
        "RankOperation": {"kind": ("rank",)},
        "ShareOfOperation": {"kind": ("share_of",)},
        "QuotientOfOperation": {"kind": ("quotient_of",)},
        "JoinOperation": {"kind": ("join",)},
        "FilterOperation": {"kind": ("filter",)},
    }
)

# The fields hashed only once set (`dfo_analysis_engine.spec.hashed_fields.HASHED_WHEN_SET`),
# by model and field, with the default at which their writer left them out.
_WHEN_SET: Final[Mapping[tuple[str, str], JsonValue]] = MappingProxyType(
    {
        ("Plan", "declined"): [],
        ("Plan", "asks"): [],
        ("Plan", "answered"): [],
        ("Plan", "dropped_asks"): [],
        ("Plan", "first_served"): None,
        ("Plan", "ask_breakdowns"): [],
        ("Plan", "asks_across_years"): [],
        ("Plan", "period_licences"): [],
        ("Plan", "rolling_copies"): [],
        ("Plan", "party_copies"): [],
        ("Plan", "share_copies"): [],
        ("Plan", "money_shares"): [],
        ("Plan", "first_years"): [],
        ("Plan", "whole_sums"): [],
        ("Plan", "scope_words"): None,
        ("Plan", "named_years"): [],
        ("Plan", "projection_asked"): False,
        ("Plan", "approved_at"): None,
        ("Decision", "scope"): None,
        ("Decision", "caveat"): None,
        ("DatasetRequirement", "across"): [],
        ("DatasetRequirement", "period_end_open"): False,
        ("DatasetRequirement", "period_latest"): False,
        ("DatasetRequirement", "search_unit"): None,
        ("DatasetRequirement", "source_ref"): None,
        ("DatasetRequirement", "source_exclude"): False,
        ("DatasetRequirement", "source_code"): None,
        ("DatasetRequirement", "breakdown"): None,
        ("DatasetRequirement", "whole_of"): None,
        ("DatasetRequirement", "scope_options"): [],
        ("GrowthRequirement", "rolling"): None,
        ("RankRequirement", "limit"): None,
        ("RankRequirement", "rolling"): None,
        ("ShareOfRequirement", "denominator_axis"): None,
        ("ShareOfRequirement", "over"): None,
        ("ShareOfOperation", "denominator_axis"): None,
        ("QuotientRequirement", "over"): None,
        ("Decline", "ask_ref"): None,
        ("AskBreakdown", "over"): [],
        ("ScopeWords", "total"): False,
        ("EvidenceIssue", "stat_var"): None,
        ("EvidenceIssue", "entities"): [],
        ("EvidenceIssue", "magnitude"): None,
        ("DecisionFixes", "across"): None,
        ("DecisionFixes", "limit"): None,
        ("DecisionFixes", "prices"): None,
        ("DecisionScope", "provenance"): None,
        ("DecisionScope", "line"): False,
        ("AggregateRequirement", "by"): None,
        ("AggregateRequirement", "without"): [],
        ("AggregateOperation", "by"): None,
        ("AggregateOperation", "without"): [],
        ("Entity", "members"): False,
        ("Entity", "dcid"): None,
        ("LeftOut", "dcid"): None,
        ("LeftOutNode", "label"): None,
        ("PeriodThreshold", "rolling"): None,
        ("PlaceLevel", "role"): None,
        ("PlaceLevel", "strict"): False,
        ("GrowthOperation", "rolling"): None,
        ("RankOperation", "limit"): None,
        ("RankOperation", "rolling"): None,
        ("SelectedSource", "measure_label"): None,
        ("SelectedSource", "concept_label"): None,
        ("SelectedSource", "published_tables"): None,
        ("SelectedSource", "elected_measure"): None,
        ("SelectedSource", "stat_var_member_count_exact"): None,
        ("SelectedSource", "served_count"): None,
        ("SelectedSource", "sums_components"): None,
        ("SelectedSource", "splices_components"): None,
        ("SelectedSource", "groups"): [],
        ("SelectedSource", "entity_refs"): {},
        ("SelectedSource", "left_out_nodes"): [],
        ("SelectedSource", "bound_refs"): [],
        ("SelectedSource", "code_paths"): {},
        ("SelectedSource", "leaf_codes"): [],
        ("SelectedSource", "open_entity_axes"): None,
        ("SelectedSource", "provider_counted"): None,
        ("SelectedSource", "unit_per_series"): None,
        ("SelectedSource", "provenance_account"): None,
        ("SelectedSource", "resolved_sources"): [],
        ("SelectedSource", "unit_in_force"): None,
        ("SelectedSource", "exact_codes"): [],
        ("SelectedSource", "slot_codes"): None,
        ("OpenAxis", "bound"): False,
        ("ResolvedGroup", "group_id"): None,
        ("ResolvedGroup", "total"): None,
        ("ResolvedGroup", "whole_of"): [],
        ("ResolvedGroup", "side_classes"): [],
        ("ResolvedGroup", "members"): [],
        ("ResolvedGroup", "outside"): [],
        ("ResolvedGroup", "inside"): [],
        ("ResolvedGroup", "left_out"): [],
        ("ResolvedGroup", "sum_differs"): False,
        ("ResolvedGroup", "holds_multilaterals"): None,
        ("MeasureAlternative", "identity"): None,
    }
)

# Earlier defaults of fields hashed only once set, by model and field, where a field
# was removed, retyped or given another default. A stored field equal to one was
# left out of its writer's hash, as one at its `_WHEN_SET` default is.
_HISTORICAL_DEFAULTS: Final[Mapping[tuple[str, str], tuple[JsonValue, ...]]] = MappingProxyType(
    {
        ("ComparisonRequirement", "accept_provider_difference"): (False,),
        ("SumOfRequirement", "accept_provider_difference"): (False,),
        ("ShareOfRequirement", "accept_provider_difference"): (False,),
        ("QuotientRequirement", "accept_provider_difference"): (False,),
        ("DatasetRequirement", "across"): (None,),
        ("SelectedSource", "bound_refs"): ({},),
        ("SelectedSource", "pinned"): (None,),
    }
)

# The fields every stored plan, submission and run record holds.
_REQUIRED: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "Plan": ("question",),
        "Submission": ("revision", "workflow", "requirements"),
        "RunRecord": (
            "run_id",
            "idempotency_key",
            "submission_digest",
            "authorisation",
            "status",
            "admitted_at",
        ),
    }
)

# The shape of a run record's `outcome`, which `RunRecord` declares as any JSON.
_OUTCOME: Final = "Accepted|MethodChoiceNeeded|Refused|RediscoveryNeeded"

# The largest integer canonical JSON (RFC 8785) encodes exactly.
_LARGEST_EXACT_INTEGER: Final = 2**53 - 1

# How deep a stored value may nest. A plan nests a few dozen levels, and a deeper
# value is refused at its path well before Python's recursion limit.
_MAX_DEPTH: Final = 200

_OUTCOME_KINDS: Final = frozenset(
    {"accepted", "method_choice_needed", "refused", "rediscovery_needed"}
)
# The outcome kinds that name the step they stopped at by its tool.
_STOPPED_AT_A_STEP: Final = frozenset({"method_choice_needed", "rediscovery_needed"})


class UnreadableCode(StrEnum):
    """Why a stored value is unreadable."""

    NOT_JSON = "not_json"
    NOT_OBJECT = "not_object"
    NOT_LIST = "not_list"
    NOT_STRING = "not_string"
    MISSING_FIELD = "missing_field"
    NESTS_TOO_DEEP = "nests_too_deep"
    NOT_CANONICAL = "not_canonical"
    NO_SINGLE_NAME = "no_single_name"
    BAD_TOOL = "bad_tool"
    UNKNOWN_TOOL = "unknown_tool"
    WRONG_SERVER = "wrong_server"
    UNKNOWN_OUTCOME = "unknown_outcome"
    UNKNOWN_AUTHORISATION = "unknown_authorisation"


class UnreadablePlanError(ValueError):
    """A stored plan, submission or run record that neither step shape reads.

    `path` is the field that fails, dotted with list indexes (`workflow.steps[2].tool`),
    with `[key]` standing for a key stored under a field that maps keys to values,
    and empty for the stored value as a whole. `code` says why. The message holds
    the path and a reason alone, since a stored value or key can hold a user's words.
    """

    def __init__(self, path: str, code: UnreadableCode, reason: str) -> None:
        super().__init__(path, code, reason)
        self.path = path
        self.code = code
        self.reason = reason

    @override
    def __str__(self) -> str:
        return f"{self.path or 'the stored value'} {self.reason}"


def migrate_step(raw_step: JsonValue) -> dict[str, JsonValue]:
    """`raw_step`, a workflow step in either shape, in the op shape.

    A legacy step's `tool` becomes `op`, its name, in the same place, and every
    other field, its pins included, stays as stored. A step already in the op shape
    is returned unchanged.

    Raises:
        UnreadablePlanError: If `raw_step` names its op in neither shape, names a
            tool or op `_LEGACY_SERVERS` does not list, names a tool on another server
            than it ran on, or holds a value
            canonical JSON cannot encode or nests too deeply.
    """
    return _migrate_step(raw_step, "")


def migrate_plan(raw: JsonValue) -> dict[str, JsonValue]:
    """The plan `raw` holds, as an object or a JSON string, with every workflow step
    in the op shape (`migrate_step`) and nothing else changed.

    Raises:
        UnreadablePlanError: If `raw` is no JSON object, lacks a field every `Plan`
            holds, holds a value canonical JSON cannot encode, nests too deeply, or
            its workflow or a step is in neither shape.
    """
    plan = _loaded(raw)
    _require_fields(plan, "Plan")
    _check(plan, "Plan", "", canonical=True)
    workflow = plan.get("workflow")
    if workflow is None:
        return plan
    return {**plan, "workflow": _migrate_workflow(workflow, "workflow")}


def migrate_submission(raw: JsonValue) -> dict[str, JsonValue]:
    """The run submission `raw` holds (`harness.pipeline.execution.records.Submission`),
    as an object or a JSON string, with every workflow step in the op shape and
    nothing else changed.

    Its `revision` stays as stored.

    Raises:
        UnreadablePlanError: If `raw` is no JSON object, lacks a field every
            `Submission` holds, holds a value canonical JSON cannot encode, nests too
            deeply, or holds no workflow either shape reads.
    """
    submission = _loaded(raw)
    _require_fields(submission, "Submission")
    _check(submission, "Submission", "", canonical=True)
    return {**submission, "workflow": _migrate_workflow(submission["workflow"], "workflow")}


def migrate_run_record(raw: JsonValue) -> dict[str, JsonValue]:
    """The run record `raw` holds (`harness.pipeline.execution.ledger.RunRecord`), as an
    object or a JSON string, with every tool holder in its outcome naming its op by
    its bare name.

    The holders are each `StepRecord` (an accepted outcome's `steps`, any outcome's
    `completed`), a `MethodChoiceNeeded` and a `RediscoveryNeeded`, at any depth of
    `also_stopped`. Each takes the op a plan step naming the same tool takes.

    Only the tool holders change. `authorisation.approved_revision`,
    `outcome.revision`, `idempotency_key`, `submission_digest` and the call names in
    `attempts` stay as stored. `legacy_key` and `legacy_digest` recompute the stored
    key and digest from the legacy rows. A record is not hashed, so its depth is
    checked and its values are not.

    Raises:
        UnreadablePlanError: If `raw` is no JSON object, lacks a field every
            `RunRecord` holds, nests too deeply, or its outcome or a tool holder is in
            neither shape.
    """
    record = _loaded(raw)
    _require_fields(record, "RunRecord")
    without_outcome = {key: value for key, value in record.items() if key != "outcome"}
    _check(without_outcome, "RunRecord", "", canonical=False)
    outcome = record.get("outcome")
    if outcome is None:
        return record
    _check(outcome, _OUTCOME, "outcome", canonical=False)
    return {**record, "outcome": _migrate_outcome(outcome, "outcome")}


def legacy_revision(raw_plan: JsonValue) -> str:
    """The revision the stored plan `raw_plan` was stored under
    (`harness.plan.model.plan.plan_revision`).

    It hashes the stored JSON as stored, less the fields a revision leaves out and
    each field its writer hashed only once set that holds its `_WHEN_SET` default
    or one in `_HISTORICAL_DEFAULTS`. Nothing is validated.

    Raises:
        UnreadablePlanError: If `raw_plan` is no JSON object, or holds a value
            canonical JSON cannot encode or nests too deeply.
    """
    return canonical_digest(legacy_revision_content(raw_plan))


def legacy_revision_content(raw_plan: JsonValue) -> JsonValue:
    """The content `legacy_revision` hashes: the stored plan `raw_plan` less the
    fields a revision leaves out, each field its writer hashed only once set at its
    default dropped. Raises what `legacy_revision` raises."""
    stored = _loaded(raw_plan)
    revised = {key: value for key, value in stored.items() if key not in _UNREVISED}
    return walked(revised, "Plan", "", 0, drop_unset=True, canonical=True)


def legacy_digest(record: JsonValue, submission: JsonValue) -> str:
    """The `submission_digest` a run `record` was admitted under, recomputed from its
    stored `submission` and its authorisation's source policy
    (`harness.pipeline.execution.ledger.submission_digest`).

    The submission is hashed as `legacy_revision` hashes a plan, its when-set fields
    at their default left out. The source policy is hashed whole, as its writer
    dumped it.

    Raises:
        UnreadablePlanError: If the record or the submission is no JSON object, the
            record holds no source policy, or either holds a value canonical JSON
            cannot encode or nests too deeply.
    """
    authorisation = _member(_loaded(record), "authorisation", "")
    policy = _member(authorisation, "source_policy", "authorisation")
    stored = _loaded(submission)
    content = {
        "submission": walked(stored, "Submission", "", 0, drop_unset=True, canonical=True),
        "source_policy": walked(
            policy, None, "authorisation.source_policy", 0, drop_unset=False, canonical=True
        ),
    }
    return canonical_digest(content)


def legacy_key(record: JsonValue, *, principal: str, conversation_id: str) -> str:
    """The `idempotency_key` a run `record` was admitted under, recomputed at
    generation 0 as its writer computed it.

    The key is the SHA-256 of the canonical JSON of caller, conversation id, task
    and generation, cut to 32 hex digits behind `rk_`. A run under a plan approval
    (`harness.pipeline.execution.entry.approved_work`) is keyed by its
    approver for the approved revision. A run under a request authorisation, which
    ran one reviewed recipe without a plan, was keyed by the principal whose turn
    ran it for `direct:<recipe_id>:<recipe_revision>:<submission_digest>`, the
    digest the record stores. `legacy_digest` checks that digest separately.

    `principal` is the `principal` column of the run's `conversations` row (the row
    `runs.conversation` names). `conversation_id` is the ledger conversation id the
    run was admitted under:
    `harness.pipeline.surface.context.ledger_conversation_id` of the principal and
    that row's `conversation_id`.

    Raises:
        UnreadablePlanError: If the record holds no authorisation of a known kind,
            or one lacking a field its key is built from.
    """
    stored = _loaded(record)
    authorisation = _member(stored, "authorisation", "")
    kind = authorisation.get("kind")
    if kind == "plan_approval":
        approver = _string(authorisation, "approver", "authorisation")
        revision = _string(authorisation, "approved_revision", "authorisation")
        caller, task = approver, f"plan:{revision}"
    elif kind == "request":
        recipe_id = _string(authorisation, "recipe_id", "authorisation")
        recipe_revision = _string(authorisation, "recipe_revision", "authorisation")
        digest = _string(stored, "submission_digest", "")
        caller, task = principal, f"direct:{recipe_id}:{recipe_revision}:{digest}"
    else:
        raise UnreadablePlanError(
            "authorisation.kind",
            UnreadableCode.UNKNOWN_AUTHORISATION,
            "names no authorisation a run was admitted under",
        )
    return _run_key(caller=caller, conversation_id=conversation_id, task=task)


def _run_key(*, caller: str, conversation_id: str, task: str) -> str:
    """The run key `harness.pipeline.execution.ledger.idempotency_key` writes at generation 0."""
    content = {
        "caller": caller,
        "conversation_id": conversation_id,
        "task": task,
        "generation": 0,
    }
    return f"rk_{canonical_digest(content)[:32]}"


# --- steps ----------------------------------------------------------------------


def _migrate_workflow(workflow: JsonValue, path: str) -> dict[str, JsonValue]:
    if not isinstance(workflow, dict):
        raise UnreadablePlanError(path, UnreadableCode.NOT_OBJECT, "is not an object")
    steps = workflow.get("steps")
    if not isinstance(steps, list):
        raise UnreadablePlanError(f"{path}.steps", UnreadableCode.NOT_LIST, "is not a list")
    migrated: list[JsonValue] = [
        _migrate_step(step, f"{path}.steps[{index}]") for index, step in enumerate(steps)
    ]
    return {**workflow, "steps": migrated}


def _migrate_step(step: JsonValue, path: str) -> dict[str, JsonValue]:
    holder = _holder(step, path)
    _check(holder, "WorkflowStep", path, canonical=True)
    name = _legacy_name(holder, path)
    return holder if name is None else _named(holder, name)


# --- run records ----------------------------------------------------------------


def _migrate_outcome(outcome: JsonValue, path: str) -> dict[str, JsonValue]:
    """`outcome` with every tool holder renamed; `_check` has bounded its depth."""
    migrated = _holder(outcome, path)
    kind = migrated.get("kind")
    if not isinstance(kind, str) or kind not in _OUTCOME_KINDS:
        raise UnreadablePlanError(
            _at(path, "kind"), UnreadableCode.UNKNOWN_OUTCOME, "names no outcome"
        )
    if kind in _STOPPED_AT_A_STEP:
        migrated = _renamed(migrated, path)
    for key in ("steps", "completed"):
        if key in migrated:
            records = _listed(migrated[key], _at(path, key))
            migrated[key] = [
                _renamed(record, f"{_at(path, key)}[{index}]")
                for index, record in enumerate(records)
            ]
    if "also_stopped" in migrated:
        stops = _listed(migrated["also_stopped"], _at(path, "also_stopped"))
        migrated["also_stopped"] = [
            _migrate_outcome(stop, f"{_at(path, 'also_stopped')}[{index}]")
            for index, stop in enumerate(stops)
        ]
    return migrated


def _renamed(holder: JsonValue, path: str) -> dict[str, JsonValue]:
    """A record's tool holder naming its op as a plan step naming the same tool does."""
    read = _holder(holder, path)
    name = _legacy_name(read, path)
    return read if name is None else _named(read, name)


# --- shapes ---------------------------------------------------------------------


def _legacy_name(holder: Mapping[str, JsonValue], path: str) -> str | None:
    """The legacy tool name `holder` names, checked against `_LEGACY_SERVERS`; `None`
    when `holder` is in the op shape."""
    if ("tool" in holder) == ("op" in holder):
        raise UnreadablePlanError(
            path, UnreadableCode.NO_SINGLE_NAME, "must name its op by one of `tool` and `op`"
        )
    if "op" in holder:
        op = holder["op"]
        if not isinstance(op, str):
            raise UnreadablePlanError(_at(path, "op"), UnreadableCode.NOT_STRING, "is not a string")
        if op not in _LEGACY_SERVERS:
            raise UnreadablePlanError(
                _at(path, "op"), UnreadableCode.UNKNOWN_TOOL, "names no tool a step called"
            )
        return None
    tool = holder["tool"]
    if not isinstance(tool, dict) or set(tool) != {"server", "name"}:
        raise UnreadablePlanError(
            _at(path, "tool"), UnreadableCode.BAD_TOOL, "is not an object of `server` and `name`"
        )
    server, name = tool["server"], tool["name"]
    if not isinstance(name, str) or name not in _LEGACY_SERVERS:
        raise UnreadablePlanError(
            _at(path, "tool.name"), UnreadableCode.UNKNOWN_TOOL, "names no tool a step called"
        )
    if server != _LEGACY_SERVERS[name]:
        raise UnreadablePlanError(
            _at(path, "tool.server"),
            UnreadableCode.WRONG_SERVER,
            "is not the server its tool ran on",
        )
    return name


def _named(holder: Mapping[str, JsonValue], op: str) -> dict[str, JsonValue]:
    """`holder` with its `tool` replaced, in place, by `op`."""
    return {
        ("op" if key == "tool" else key): (op if key == "tool" else value)
        for key, value in holder.items()
    }


def _require_fields(stored: Mapping[str, JsonValue], model: str) -> None:
    """Refuse `stored` unless it holds every field `_REQUIRED` lists for `model`."""
    for name in _REQUIRED[model]:
        if name not in stored:
            raise UnreadablePlanError(name, UnreadableCode.MISSING_FIELD, "is missing")


# --- walking stored JSON ----------------------------------------------------------


def _check(value: JsonValue, shape: str | None, path: str, *, canonical: bool) -> None:
    """Refuse `value` where it nests more than `_MAX_DEPTH` levels and, with
    `canonical`, where it holds a value canonical JSON cannot encode, at the path
    `walked` names."""
    walked(value, shape, path, 0, drop_unset=False, canonical=canonical)


def walked(
    value: JsonValue,
    shape: str | None,
    path: str,
    depth: int,
    *,
    drop_unset: bool,
    canonical: bool,
) -> JsonValue:
    """Stored `value`, read against `shape`, the models `_SHAPES` names for it or
    `None` where it names none, and checked at every level.

    With `drop_unset`, each model field hashed only once set that holds its
    `_WHEN_SET` default or a default in `_HISTORICAL_DEFAULTS` is left out, as
    `dfo_analysis_engine.spec.hashed_fields.revision_content` leaves it out. Everything
    else is kept as stored, a key no model declares included. With `canonical`, a
    non-finite number, an integer beyond 2**53 - 1, and a string or key that is not
    valid UTF-8 are refused.

    Raises:
        UnreadablePlanError: For a value nesting more than `_MAX_DEPTH` levels, or,
            with `canonical`, a value canonical JSON cannot encode.
    """
    if depth > _MAX_DEPTH:
        raise UnreadablePlanError(path, UnreadableCode.NESTS_TOO_DEEP, "nests too deeply")
    if isinstance(value, dict):
        model = _model_for(value, shape)
        if model is not None:
            return _walked_model(
                value, model, path, depth, drop_unset=drop_unset, canonical=canonical
            )
        item = _inner(shape, "{}")
        out: dict[str, JsonValue] = {}
        for key, member in value.items():
            if canonical:
                _require_utf8(key, f"{path}[key]")
            out[key] = walked(
                member, item, f"{path}[key]", depth + 1, drop_unset=drop_unset, canonical=canonical
            )
        return out
    if isinstance(value, list):
        item = _inner(shape, "[]")
        return [
            walked(
                member,
                item,
                f"{path}[{index}]",
                depth + 1,
                drop_unset=drop_unset,
                canonical=canonical,
            )
            for index, member in enumerate(value)
        ]
    if canonical:
        _require_canonical(value, path)
    return value


def _walked_model(
    value: Mapping[str, JsonValue],
    model: str,
    path: str,
    depth: int,
    *,
    drop_unset: bool,
    canonical: bool,
) -> dict[str, JsonValue]:
    fields = _SHAPES[model]
    out: dict[str, JsonValue] = {}
    for key, member in value.items():
        if drop_unset and _at_a_default(model, key, member):
            continue
        if key in fields:
            out[key] = walked(
                member,
                fields[key],
                _at(path, key),
                depth + 1,
                drop_unset=drop_unset,
                canonical=canonical,
            )
            continue
        # The path stops at the model, since an undeclared key can hold a user's words.
        try:
            if canonical:
                _require_utf8(key, path)
            out[key] = walked(
                member, None, path, depth + 1, drop_unset=drop_unset, canonical=canonical
            )
        except UnreadablePlanError as exc:
            raise UnreadablePlanError(
                path, exc.code, f"holds an undeclared key that {exc.reason}"
            ) from None
    return out


def _require_canonical(value: JsonValue, path: str) -> None:
    """Refuse a scalar canonical JSON (RFC 8785) cannot encode."""
    if isinstance(value, str):
        _require_utf8(value, path)
    elif isinstance(value, float) and not math.isfinite(value):
        raise UnreadablePlanError(path, UnreadableCode.NOT_CANONICAL, "is not a finite number")
    elif (
        isinstance(value, int)
        and not isinstance(value, bool)
        and abs(value) > _LARGEST_EXACT_INTEGER
    ):
        raise UnreadablePlanError(
            path, UnreadableCode.NOT_CANONICAL, "is an integer canonical JSON cannot encode"
        )


def _require_utf8(text: str, path: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise UnreadablePlanError(
            path, UnreadableCode.NOT_CANONICAL, "is not valid UTF-8"
        ) from None


def _at_a_default(model: str, key: str, member: JsonValue) -> bool:
    """Whether stored `member` of `model`'s `key` sat at a default its writer left out."""
    defaults = list(_HISTORICAL_DEFAULTS.get((model, key), ()))
    if (model, key) in _WHEN_SET:
        defaults.append(_WHEN_SET[model, key])
    return any(_same_json(member, default) for default in defaults)


def _same_json(left: JsonValue, right: JsonValue) -> bool:
    """Whether two JSON values are equal as JSON, where `False` is not `0`."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    return left == right


def _inner(shape: str | None, brackets: str) -> str | None:
    """The shape of each member of a value of `shape`, when `shape` is a list (`[]`)
    or a mapping (`{}`) as `brackets` asks; `None` otherwise."""
    if shape is not None and shape[0] == brackets[0] and shape[-1] == brackets[1]:
        return shape[1:-1]
    return None


def _model_for(value: Mapping[str, JsonValue], shape: str | None) -> str | None:
    """The model among those `shape` names that `value` was dumped from, or `None`.

    Models are told apart by their `_TAGS` (a requirement's `kind`), then by which
    models declare every key `value` holds. Models neither rule tells apart read as
    no model.
    """
    if shape is None or shape[0] in "[{":
        return None
    models = shape.split("|")
    if len(models) == 1:
        return models[0]
    tagged = [model for model in models if _tags_agree(value, model)]
    if len(tagged) == 1:
        return tagged[0]
    fitting = [model for model in tagged or models if set(value) <= set(_SHAPES[model])]
    return fitting[0] if len(fitting) == 1 else None


def _tags_agree(value: Mapping[str, JsonValue], model: str) -> bool:
    """Whether `value` holds each tag of `model` at one of its values."""
    tags = _TAGS.get(model, {})
    return bool(tags) and all(value.get(name) in allowed for name, allowed in tags.items())


# --- reading --------------------------------------------------------------------


def _loaded(raw: JsonValue) -> dict[str, JsonValue]:
    """`raw`, a JSON object or a JSON string of one, as a fresh top-level dict."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, RecursionError):
            raise UnreadablePlanError(
                "", UnreadableCode.NOT_JSON, "is not JSON this code reads"
            ) from None
    if not isinstance(raw, dict):
        raise UnreadablePlanError("", UnreadableCode.NOT_OBJECT, "is not a JSON object")
    return dict(raw)


def _member(stored: Mapping[str, JsonValue], key: str, path: str) -> dict[str, JsonValue]:
    return _holder(stored.get(key), _at(path, key))


def _string(stored: Mapping[str, JsonValue], key: str, path: str) -> str:
    value = stored.get(key)
    if not isinstance(value, str):
        raise UnreadablePlanError(_at(path, key), UnreadableCode.NOT_STRING, "is not a string")
    return value


def _holder(value: JsonValue, path: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise UnreadablePlanError(path, UnreadableCode.NOT_OBJECT, "is not an object")
    return dict(value)


def _listed(value: JsonValue, path: str) -> list[JsonValue]:
    if not isinstance(value, list):
        raise UnreadablePlanError(path, UnreadableCode.NOT_LIST, "is not a list")
    return value


def _at(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key
