"""The plan card's step rows, labels and sentences, read off each requirement of a `Plan`."""

from __future__ import annotations

import re
import typing
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from types import MappingProxyType

from common.mcp.echoed_text import quoted_value
from common.reading.lists import joined
from common.reading.role_nouns import MEMBER_NOUNS, role_nouns

from harness.cards.plan_card.sentence_tables import decline_reason
from harness.pipeline.evidence.entities import left_out_codes, left_out_node, open_axes_for
from harness.plan.model.decisions import Decision, ResolvedBy, is_scope_choice, is_search_pin
from harness.plan.model.phrasing import (
    among_phrase,
    datasets_of,
    denominator_scope_phrase,
    entities_phrase,
    kept_level,
    level_noun,
    limit_phrase,
    narrowing_step,
    per_period_phrase,
    pluralize,
    shared_place_phrase,
)
from harness.plan.model.plan import (
    Plan,
    answering_results,
    compiled_source,
    covered,
    frame_shapes,
    plan_origins,
    unsplit,
)
from harness.plan.model.requirements import (
    AggregateRequirement,
    ComparisonRequirement,
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    FilterRequirement,
    GrowthRequirement,
    JoinRequirement,
    QuotientRequirement,
    RankRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
    inputs_of,
    left_out_beneath,
    members_named,
    whole_side,
)
from harness.plan.model.text import authored_text
from harness.plan.search.breakdowns import breakdown_level
from harness.plan.search.families import stat_var_count
from harness.plan.shapes.rules import FrameShape, RoleDimension, TimeLabel
from harness.plan.terms.parties import COUNTRY, across_party, flow_side, role_party, singular
from harness.plan.terms.records import (
    Breakdown,
    DenominatorScope,
    EntityIn,
    EvidenceIssue,
    GroupBy,
    GrowthChange,
    LeftOut,
    MemberIn,
    PeriodIn,
    PeriodThreshold,
    PlaceLevel,
    PlaceType,
    Predicate,
    Reduction,
    RelativePeriod,
    RollingWindow,
    StatVarReading,
    ValueThreshold,
    key_phrases,
)
from harness.plan.terms.workflow import ReadingSetBy, SelectedSource, Workflow, WorkflowStep

REDUCTION_WORDS: dict[Reduction, str] = {
    Reduction.SUM: "total",
    Reduction.MEAN: "average",
    Reduction.MAX: "highest",
    Reduction.MIN: "lowest",
}


def reduced_name(reduction: Reduction, name: str, *, joined: str = " ") -> str:
    """`name` after the word for `reduction` and `joined`, or with the word said once
    where `name` already opens with it."""
    word = REDUCTION_WORDS[reduction]
    first, _, rest = name.partition(" ")
    return f"{word} {rest}".rstrip() if first.casefold() == word else f"{word}{joined}{name}"


THRESHOLD_WORDS: dict[str, str] = {
    "gt": "more than",
    "gte": "at least",
    "lt": "less than",
    "lte": "at most",
    "eq": "exactly",
    "ne": "not",
}


def shown_plan(plan: Plan) -> Plan:
    """`plan` as the model wrote it, its compiled parts folded to match.

    The plan as stored runs a dataset read from its first year beside a copy
    of each step between it and its rolling-start readers
    (`Plan.rolling_copies`). The card, the plan record and the planner's
    digest name the model's steps only. This is `harness.plan.model.plan.unsplit`
    without the copies' operations, workflow steps, evidence bindings and
    the sources compiled for those bindings, and with a warning that names
    a copy naming its origin, once. It keeps the aggregates `propose_plan`
    added to sum a whole (`Plan.whole_sums`), each a row of its own; the
    planner's digest leaves them out
    (`harness.agents.host.switch_outcome.as_authored`).

    The result is a view for reading and is not validated. Shapes, which
    need the first years, are read off `plan` itself (`answer_scopes`).
    """
    origins = plan_origins(plan)
    shown = unsplit(plan)
    if not origins:
        return shown
    update: dict[str, object] = {}
    copied_operations: set[str] = set()
    if plan.translation is not None:
        copied_operations = {
            operation.id
            for operation in plan.translation.operations
            if operation.requirement_id in origins
        }
        update["translation"] = plan.translation.model_copy(
            update={
                "operations": tuple(
                    operation
                    for operation in plan.translation.operations
                    if operation.id not in copied_operations
                )
            }
        )
    if plan.workflow is not None:
        update["workflow"] = _without_copies(plan.workflow, origins, copied_operations)
    return shown.model_copy(update=update)


def _without_copies(
    workflow: Workflow, origins: Mapping[str, str], copied_operations: Collection[str]
) -> Workflow:
    """`workflow` without the steps carrying out `copied_operations` and the evidence bound to a copy.

    A binding's source is the one at its own position in `sources`
    (`Workflow.source_of`), so a copy's binding takes that source with it.

    A warning names the requirement the model wrote, and its prose names no
    copy (`harness.plan.model.text.authored_text`). Where a copy holds warnings of a
    code, they stand in for its origin's of that code: the copy reads the
    origin's stated years over a retrieval from the dataset's first year,
    and its finding says both.
    """
    copied = {
        index
        for index, binding in enumerate(workflow.evidence_bindings)
        if binding.requirement_id in origins
    }
    sources = tuple(
        source
        for index, source in enumerate(workflow.sources)
        if not (index in copied and workflow.evidence_bindings[index].spec_id == source.spec_id)
    )
    on_copies = {
        (origins[issue.requirement_id], issue.code)
        for issue in workflow.warnings
        if issue.requirement_id in origins
    }
    warnings: list[EvidenceIssue] = []
    for issue in workflow.warnings:
        if (issue.requirement_id, issue.code) in on_copies:
            continue
        named = issue.model_copy(
            update={
                "requirement_id": origins.get(issue.requirement_id, issue.requirement_id),
                "detail": authored_text(issue.detail, origins),
            }
        )
        if named not in warnings:
            warnings.append(named)
    return workflow.model_copy(
        update={
            "steps": tuple(
                step for step in workflow.steps if step.operation_id not in copied_operations
            ),
            "sources": sources,
            "evidence_bindings": tuple(
                binding
                for index, binding in enumerate(workflow.evidence_bindings)
                if index not in copied
            ),
            "warnings": tuple(warnings),
        }
    )


def step_rows(plan: Plan) -> list[dict[str, object]]:
    """One row per compiled workflow step, in the order the workflow runs them.

    A step carrying out a copy the split added (`shown_plan`) has no row.
    Each row is the step's `id`, a composed `label` and `description`
    (`_label` and `sentence`, read off the requirement the step's
    operation carries out), and `args`, the step's own literal arguments,
    unchanged. The description of a step whose result answers
    (`answer_scopes`) ends with how many figures that result gives, so the
    card the user approves states the result's scope.

    Requires a plan carrying a `translation` and a `workflow`. A step is
    something a compiled plan has, between `with_translation` and `approve`.
    """
    assert plan.translation is not None, "step_rows needs a plan carrying a translation"
    assert plan.workflow is not None, "step_rows needs a plan carrying a workflow"
    shown = shown_plan(plan)
    return [
        {
            "id": step.id,
            "label": _label(requirement, shown),
            "description": with_result(sentence(requirement, shown), result),
            "args": dict(step.args),
        }
        for step, requirement, result in stepped(plan, shown)
    ]


def stepped(
    plan: Plan, shown: Plan
) -> Iterator[tuple[WorkflowStep, EvidenceRequirement, str | None]]:
    """Each workflow step of `shown`, `plan` folded (`shown_plan`), in the order the
    workflow runs them, with the requirement its operation carries out and the
    scope its result gives where that result answers (`answer_scopes`), else `None`.
    The row core `step_rows` and `card_rows` share; requires a compiled plan."""
    assert shown.translation is not None
    assert shown.workflow is not None
    scopes = answer_scopes(plan)
    operations_by_id = {operation.id: operation for operation in shown.translation.operations}
    for step in shown.workflow.steps:
        requirement = shown.requirement(operations_by_id[step.operation_id].requirement_id)
        yield step, requirement, scopes.get(requirement.id)


def with_result(description: str, result: str | None) -> str:
    """`description` ending with the scope `result` an answering step's result gives."""
    return description if result is None else f"{description} Result: {result}."


def side_named(side: RequirementSide, name: str) -> str:
    """`name`, what `side` reads, with the one entity it narrows to
    (`RequirementSide.entity`) when it names one, so two sides of one
    retrieval read apart: "grant equivalents for United States"."""
    return f"{name} for {side.entity}" if side.entity is not None else name


def listed_slots(plan: Plan) -> dict[str, str]:
    """Each slot of `plan`'s decisions mapped to the slot of the listed decision stating it.

    Search pins whose decisions state the same description and the same
    chosen label, such as a share's numerator and denominator sources both
    counted as gross disbursements, map to one of them: the first one the
    user settled, else the first. Their options are left out of the
    comparison, since the card and the plan record show no options, and two
    sources offering different other counts make the same choice. A search
    pin whose choice names a spec_id has no entry. Scope decisions of
    several sources map to one of them, chosen the same way, when they
    settle the same axis on the same option with the same options, each as
    available as in the others, so the row reads true for every source it
    stands for. Every other decision maps to its own slot.
    """
    listed: dict[str, str] = {}
    same_choice: dict[tuple[object, ...], list[Decision]] = {}
    for decision in plan.decisions:
        if is_scope_choice(decision):
            assert decision.scope is not None
            key = (decision.scope.axis, decision.chosen, decision.options, decision.scope.options)
            same_choice.setdefault(key, []).append(decision)
        elif not is_search_pin(decision):
            listed[decision.slot] = decision.slot
        elif not SPEC_ID.search(decision.chosen):
            same_choice.setdefault((decision.description, decision.chosen), []).append(decision)
    for pins in same_choice.values():
        kept = next((pin for pin in pins if pin.resolved_by is ResolvedBy.USER), pins[0])
        listed.update(dict.fromkeys((pin.slot for pin in pins), kept.slot))
    return listed


# A spec_id as `harness.plan.terms.records.SpecId` states it, anywhere in a text.
SPEC_ID = re.compile(r"spec_[0-9a-f]{32}")


def decision_steps(plan: Plan) -> dict[str, list[str]]:
    """The plan card's steps each listed decision applies to, by the decision's slot.

    A decision applies to the steps carrying out a requirement that cites it,
    a cited slot standing for the listed decision stating it as in
    `requirement_rows`, and to every step reading their results, directly or
    through other steps. Steps are the card's (`card_rows`), in its order. A
    rolling copy is left out, and a step reading through one is kept. A
    decision no requirement cites applies to the whole plan and names every
    step. Requires a compiled plan, as `card_rows` does.
    """
    assert plan.translation is not None, "decision_steps needs a plan carrying a translation"
    assert plan.workflow is not None, "decision_steps needs a plan carrying a workflow"
    listed = listed_slots(plan)
    requirement_of = {
        operation.id: operation.requirement_id for operation in plan.translation.operations
    }
    citing: dict[str, set[str]] = defaultdict(set)
    for requirement in plan.evidence_requirements:
        for slot in requirement.decision_ids:
            if slot in listed:
                citing[listed[slot]].add(requirement.id)
    shown = shown_plan(plan).workflow
    card = [step.id for step in shown.steps] if shown is not None else []
    steps: dict[str, list[str]] = {}
    for slot in dict.fromkeys(listed.values()):
        if not citing[slot]:
            steps[slot] = card
            continue
        reached: set[str] = set()
        # The workflow lists a step after every step it reads, so one pass
        # reaches every reader.
        for step in plan.workflow.steps:
            reads = any(b.from_step in reached for b in step.bindings.values())
            if reads or requirement_of.get(step.operation_id) in citing[slot]:
                reached.add(step.id)
        steps[slot] = [step_id for step_id in card if step_id in reached]
    return steps


def card_steps(plan: Plan) -> dict[str, str]:
    """The plan card's step (`card_rows`) each workflow step of `plan` runs for, by step id.

    A step the card shows runs for itself, and a step carrying out a rolling
    copy (`Plan.rolling_copies`) for the step carrying out the requirement it
    copies. A step the card shows no row for, and whose origin it shows none
    for either, has no entry. Requires a compiled plan, as `card_rows` does.
    """
    assert plan.translation is not None, "card_steps needs a plan carrying a translation"
    assert plan.workflow is not None, "card_steps needs a plan carrying a workflow"
    shown = shown_plan(plan).workflow
    card = {step.id for step in shown.steps} if shown is not None else set()
    requirement_of = {
        operation.id: operation.requirement_id for operation in plan.translation.operations
    }
    step_of = {
        requirement_of[step.operation_id]: step.id
        for step in plan.workflow.steps
        if step.id in card and step.operation_id in requirement_of
    }
    origins = plan_origins(plan)
    steps: dict[str, str] = {}
    for step in plan.workflow.steps:
        origin = origins.get(requirement_of.get(step.operation_id, ""))
        if step.id in card:
            steps[step.id] = step.id
        elif origin is not None and origin in step_of:
            steps[step.id] = step_of[origin]
    return steps


def requirement_rows(plan: Plan) -> list[dict[str, object]]:
    """One row per evidence requirement the plan states: id, kind, its decisions, and a sentence.

    A requirement's decisions are those `shown_decisions` lists, each cited
    slot replaced by the slot of the listed decision stating its choice.
    """
    listed = listed_slots(plan)
    shown = shown_plan(plan)
    return [
        {
            "id": requirement.id,
            "kind": requirement.kind,
            "decision_ids": list(
                dict.fromkeys(listed[slot] for slot in requirement.decision_ids if slot in listed)
            ),
            "sentence": sentence(requirement, shown),
        }
        for requirement in shown.evidence_requirements
    ]


def operation_rows(plan: Plan) -> list[dict[str, object]]:
    """One row per operation the translator proposed: id, kind, its requirement, and a sentence.

    The sentence is read off the requirement the operation carries out, the
    same one `requirement_rows` reads for that requirement. An operation
    states no calculation field a requirement does not already state
    (`harness.plan.model.proof.mismatches` is what proves the two agree).

    Requires a plan carrying a `translation`.
    """
    assert plan.translation is not None, "operation_rows needs a plan carrying a translation"
    shown = shown_plan(plan)
    assert shown.translation is not None
    rows: list[dict[str, object]] = []
    for operation in shown.translation.operations:
        requirement = shown.requirement(operation.requirement_id)
        rows.append(
            {
                "id": operation.id,
                "kind": operation.kind,
                "requirement_id": operation.requirement_id,
                "sentence": sentence(requirement, shown),
            }
        )
    return rows


_NO_REASONS: Mapping[int, str] = MappingProxyType({})


def ask_rows(plan: Plan, reasons: Mapping[int, str] = _NO_REASONS) -> list[dict[str, object]]:
    """One row per ask the plan accounts for, in the brief's order.

    Each row is the `ask`, `answered_by`, the ids of the workflow steps
    whose results answer it, `declined`, the code it was declined under,
    `reason`, why in words (`harness.cards.plan_card.sentence_tables.decline_reason`, with
    `reasons`, what `harness.plan.state.plan_slots.DECLINE_REASONS_SLOT` holds), and
    `not_computed`, the part the decline names in the user's words. The last three are `None`
    for an ask the plan answers whole; an ask answered in part carries
    both `answered_by` and a decline. `dropped` says the user's amendment
    removed the ask (`Plan.dropped_asks`), and such a row names no step and
    no decline. A step's id is that of the operation carrying out its
    requirement (`harness.plan.terms.workflow.WorkflowStep`).

    Requires a plan carrying a `translation`.
    """
    assert plan.translation is not None, "ask_rows needs a plan carrying a translation"
    step_of = {op.requirement_id: op.id for op in plan.translation.operations}
    answered_by = {
        answer.ask: [step_of[output] for output in answer.outputs] for answer in plan.answered
    }
    declined = {d.ask_ref: d for d in plan.declined if d.ask_ref is not None}
    rows: list[dict[str, object]] = []
    for number, ask in enumerate(plan.asks):
        decline = declined.get(number)
        rows.append(
            {
                "ask": ask,
                "answered_by": answered_by.get(number, []),
                "declined": decline.code if decline is not None else None,
                "reason": decline_reason(decline.code, reasons.get(number))
                if decline is not None
                else None,
                "not_computed": decline.ask if decline is not None else None,
                "dropped": number in plan.dropped_asks,
            }
        )
    return rows


def answer_scopes(plan: Plan) -> dict[str, str]:
    """How many figures each answering result gives, and over which years, in words, by id.

    Those are the requirements `harness.plan.model.plan.answering_results` names, the
    set the result-scope rule checks.
    """
    shapes = frame_shapes(plan)
    return {output: _scope_phrase(shapes[output], plan) for output in answering_results(plan)}


def _scope_phrase(shape: FrameShape, plan: Plan) -> str:
    """How many figures a result of `shape` gives, and over which years, in words.

    Read off the result's shape (`harness.plan.model.plan.frame_shapes`): one figure
    per member of each party it keeps apart, per year when it keeps a
    series of years, then the years it covers. "one figure per donor,
    2015-2022" is a growth kept per member of an `across`; "one figure,
    2015-2022" is the same growth over their sum. A party is kept apart
    when its members are open (`across`) or a breakdown's codes, or when
    the requirement names several of them or a set's members.
    """
    phrase = "one figure" + "".join(f" per {word}" for word in kept_words(shape, plan))
    if shape.period is None:
        return phrase
    years = (
        str(shape.period.start)
        if shape.period.start == shape.period.end
        else f"{shape.period.start}-{shape.period.end}"
    )
    return f"{phrase}, {years}"


def kept_words(shape: FrameShape, plan: Plan) -> list[str]:
    """What a result of `shape` keeps one figure per, in words: each party it
    keeps apart (`_kept_apart`), then "year" when it keeps a series of
    years. Empty for one figure."""
    per = [
        singular(role.role) if role.role is not None else "place"
        for role in shape.roles
        if _kept_apart(role, plan)
    ]
    if (
        shape.time is TimeLabel.OBSERVATION
        and shape.period is not None
        and (shape.period.start != shape.period.end)
    ):
        per.append("year")
    return per


def _kept_apart(role: RoleDimension, plan: Plan) -> bool:
    """Whether a result keeps one figure per member of `role`'s party."""
    if role.open or role.breakdown:
        return True
    dataset = plan.requirement(role.requirement_id)
    assert isinstance(dataset, DatasetRequirement)
    named = [entity for entity in covered(dataset, plan).entities if entity.role == role.role]
    if not named:
        # A whole reads the side it opens as one total. Any other side no entity names holds
        # the members a filter keeps (`MemberIn`).
        opened = whole_side(dataset.whole_of.axis) if dataset.whole_of is not None else None
        if opened is not None and role.role is not None and role_party(role.role) == opened:
            return False
        return not role.single
    return len(named) > 1 or any(entity.members for entity in named)


def _group_by_phrase(
    group_by: Sequence[GroupBy],
    *,
    by: str | None = None,
    breakdown: Breakdown | None = None,
    grouped: bool = False,
) -> str:
    """`group_by` in words, after "grouped" when `grouped`. A group by breakdown names
    the dimension of `breakdown`, the one the aggregate's input states, and one by
    entity the side `by` where the aggregate states it. An empty group
    is one figure over whatever years and parties the input holds, and codes where it
    carries a breakdown, which a filter or a named side may narrow, so it names none
    of them."""
    if not group_by:
        read = "years, parties and codes" if breakdown is not None else "years and parties"
        return f"as one figure over all the {read} read"
    words = {
        GroupBy.PERIOD: "year",
        GroupBy.ENTITY: "entity" if by is None else singular(by),
        GroupBy.BREAKDOWN: breakdown.dimension.value if breakdown is not None else "breakdown",
    }
    phrase = " and ".join(f"by {words[key]}" for key in GroupBy if key in group_by)
    return f"grouped {phrase}" if grouped else phrase


def breakdown_of(requirement: EvidenceRequirement, plan: Plan) -> Breakdown | None:
    """The breakdown the one dataset requirement `requirement` reads states, or `None`."""
    breakdowns = {
        dataset.breakdown
        for dataset in datasets_of(requirement, plan)
        if dataset.breakdown is not None
    }
    return breakdowns.pop() if len(breakdowns) == 1 else None


def _breakdown_clause(
    breakdown: Breakdown, source: SelectedSource | None, left_out: Sequence[LeftOut] = ()
) -> str:
    """How a retrieval breaks its total down, in words, at the level it reads.

    With a selected source that is the level the codes it names set
    (`harness.plan.search.breakdowns.breakdown_level`); before compile, or with a named
    code's path unread, the plan's own.
    """
    read = None
    if source is not None:
        read = breakdown_level(breakdown, source, left_out=left_out_codes(source, left_out))
    depth = breakdown.level if read is None else read
    level = (
        "the top level of its hierarchy"
        if depth == 0
        else f"level {depth} below the top of its hierarchy"
    )
    return f"broken down by {breakdown.dimension.value}, each code rolled up to {level}"


# What follows a year, or a span of years, that moves with the newest year the
# data holds. The years beside it are the ones the plan read.
FOLLOWING = ", following the newest year"
# The same, after a selected source's sentence, which states the years it read.
_FOLLOWING_YEARS = "the years follow the newest year"


def following(rolling: RollingWindow | None) -> str:
    """How a window's years follow the newest data, as a clause after them; empty for fixed years."""
    if rolling is None:
        return ""
    if rolling.window_start is not None and rolling.window_end is not None:
        return FOLLOWING
    end = "start" if rolling.window_start is not None else "end"
    return f", the {end} following the newest year"


def listed_years(listed: PeriodIn, conjunction: str) -> str:
    """`listed`'s years in words: "2019", "2019 and 2023", "2000, 2010 and 2020"."""
    *first, last = map(str, listed.years)
    return f"{', '.join(first)} {conjunction} {last}" if first else last


def _predicate_phrase(predicate: Predicate) -> str:
    if isinstance(predicate, EntityIn | MemberIn):
        subject = predicate.role or "the entity"
        return f"{subject} is one of {', '.join(predicate.names)}"
    if isinstance(predicate, PeriodThreshold):
        following = FOLLOWING if predicate.rolling is not None else ""
        return f"the year is {THRESHOLD_WORDS[predicate.op]} {predicate.year}{following}"
    if isinstance(predicate, PeriodIn):
        return f"the year is {listed_years(predicate, 'or')}"
    if isinstance(predicate, ValueThreshold):
        return f"the value is {THRESHOLD_WORDS[predicate.op]} {predicate.value}"
    if isinstance(predicate, PlaceLevel):
        subject = predicate.role or "place"
        return f"the {subject} is a {level_noun(predicate.level)}"
    raise AssertionError(f"unhandled predicate kind: {predicate!r}")


def _latest_years(predicates: Sequence[Predicate]) -> tuple[int, int] | None:
    """The first and last of the latest years two thresholds keep between them, both ends
    moving with the newest year; `None` for any other predicates."""
    match predicates:
        case [
            PeriodThreshold(op="gte", rolling=RelativePeriod(offset=back), year=start),
            PeriodThreshold(op="lte", rolling=RelativePeriod(offset=0), year=end),
        ]:
            if end - start == -back:
                return start, end
    return None


def latest_years_label(predicates: Sequence[Predicate]) -> str | None:
    """The label of a filter keeping its latest years alone: "Keep the latest 5 years"."""
    if (kept := _latest_years(predicates)) is None:
        return None
    count = kept[1] - kept[0] + 1
    return "Keep the latest year" if count == 1 else f"Keep the latest {count} years"


def _predicates_phrase(predicates: Sequence[Predicate]) -> str:
    if (kept := _latest_years(predicates)) is not None:
        start, end = kept
        if start == end:
            return f"the year is the latest, {end}{FOLLOWING}"
        return f"the year is one of the latest {end - start + 1}, {start} to {end}{FOLLOWING}"
    return " and ".join(_predicate_phrase(predicate) for predicate in predicates)


def without_words(requirement: EvidenceRequirement, *, stated: int | None = None) -> str:
    """Who `requirement`'s own sum leaves out, as the words after what it sums: " without
    France and Germany"; empty for a step leaving nobody out. With `stated`, it names that
    many of them and counts the rest: " without France, Germany and 4 others", or by the
    noun of their side where it names none: " without 2 providers"."""
    if not isinstance(requirement, AggregateRequirement) or not requirement.without:
        return ""
    names = list(dict.fromkeys(one.name for one in requirement.without))
    if stated is not None and (rest := len(names) - stated) > 0:
        nouns = {_side_nouns(one.role) for one in requirement.without}
        one, several = nouns.pop() if len(nouns) == 1 else MEMBER_NOUNS
        if stated:
            one, several = "other", "others"
        names = [*names[:stated], f"{rest} {several if rest > 1 else one}"]
    return f" without {joined(names, oxford=False)}"


# The role column that names the members of a side whose own word `role_nouns` does not know.
_SIDE_COLUMNS = {"donor": "origin", COUNTRY: "observationAbout"}


def _side_nouns(role: str) -> tuple[str, str]:
    """The singular and plural nouns for the members of the side `role` a sum leaves out:
    a flow's or a place's as `role_nouns` words them, else the word itself, as "sector"."""
    nouns = role_nouns(_SIDE_COLUMNS.get(role, role))
    return (role, pluralize(role)) if nouns == MEMBER_NOUNS else nouns


# What a title says where the words for who is left out are too long for it.
SOME_LEFT_OUT = "some members left out"

# How a title names the two sides of a step, in the order `inputs_of` gives them.
_TITLE_SIDES: Mapping[type, tuple[str, str]] = {
    ShareOfRequirement: ("the part", "of a total"),
    QuotientRequirement: ("the amount", "divided by a total"),
    SumOfRequirement: ("the first part", "the second part"),
    ComparisonRequirement: ("the first figure", "the second figure"),
    JoinRequirement: ("the first figure", "the second figure"),
}


def left_out_clause(
    requirement: EvidenceRequirement, plan: Plan, *, stated: int | None = None
) -> str | None:
    """Who `requirement`'s value leaves out, as a clause of a title or a summary, or `None`
    where it leaves nobody out. The two sides of a step that leave out different members
    are told apart: "of a total without France" for a share whose whole does, and the
    side's measure for any other, "ODA without France". With `stated`, taken as
    `without_words` takes it, the clause is a title's, and names a side in a few words
    (`_TITLE_SIDES`): "the part without France"."""
    if isinstance(requirement, DatasetRequirement):
        return None
    reads = [plan.requirement(read) for read in inputs_of(requirement)]
    clauses = [left_out_clause(read, plan, stated=stated) for read in reads]
    own = without_words(requirement, stated=stated).strip()
    if len(clauses) == 1:
        return " and ".join(filter(None, [clauses[0], own])) or None
    first, second = clauses
    if first == second:
        return first
    sides = (
        [_measure_alone(read, plan) for read in reads]
        if stated is None
        else _TITLE_SIDES[type(requirement)]
    )
    said = [
        f"{side} {clause}"
        for side, clause in zip(sides, clauses, strict=True)
        if clause is not None
    ]
    if isinstance(requirement, ShareOfRequirement) and second is not None:
        said[-1] = f"of a total {second}"
    return " and ".join(said)


def _measure_alone(requirement: EvidenceRequirement, plan: Plan) -> str:
    """The measure of `requirement` (`measure_of`), without who its sums leave out."""
    while isinstance(
        requirement, AggregateRequirement | GrowthRequirement | RankRequirement | FilterRequirement
    ):
        requirement = plan.requirement(requirement.input_id)
    return measure_of(requirement, plan)


def _member_notes(requirement: AggregateRequirement | FilterRequirement, plan: Plan) -> str:
    """What a reader needs to know of the members `requirement` leaves out or keeps, as
    sentences: who a name stands for where the user picked several parties for it, and that a
    group left out stands for its members today in every year."""
    sources = [
        source
        for dataset in datasets_of(requirement, plan)
        if (source := selected_source(dataset.id, plan)) is not None
    ]
    several: dict[str, list[str]] = {}
    groups: list[str] = []
    for one in members_named(requirement):
        nodes = [node for each in sources if (node := left_out_node(one, each)) is not None]
        label = next((node.label for node in nodes if node.label is not None), None)
        if label is not None:
            several.setdefault(one.name, []).append(label)
        if any(node.group for node in nodes):
            groups.append(label or one.name)
    notes = "".join(
        f" {name} here is {joined(labels, oxford=False)}." for name, labels in several.items()
    )
    if not groups:
        return notes
    return (
        f"{notes} Today's members of {joined(groups, oxford=False)} are left out in every year, "
        "whenever they joined."
    )


def _kept_clause(requirement: EvidenceRequirement) -> str:
    """The members a filter keeps of a side no entity names (`MemberIn`), as the words after
    the measure it reads: " for the World Bank"; empty for any other step."""
    if not isinstance(requirement, FilterRequirement):
        return ""
    names = dict.fromkeys(one.name for one in members_named(requirement))
    return for_clause(joined(list(names), oxford=False))


def measure_of(requirement: EvidenceRequirement, plan: Plan) -> str:
    """The measure `requirement`'s value is ultimately a reading of, in words.

    A derived requirement restates no measure of its own, so this walks
    `input_id` (or the relevant side) back to the dataset requirement, or
    requirements, it ultimately reads.
    """
    if isinstance(requirement, DatasetRequirement):
        return _dataset_measure(requirement, plan)
    if isinstance(
        requirement, (AggregateRequirement, GrowthRequirement, RankRequirement, FilterRequirement)
    ):
        read = measure_of(plan.requirement(requirement.input_id), plan)
        return f"{read}{without_words(requirement)}{_kept_clause(requirement)}"
    if isinstance(requirement, ComparisonRequirement):
        minuend = measure_of(plan.requirement(requirement.minuend.input_id), plan)
        subtrahend = measure_of(plan.requirement(requirement.subtrahend.input_id), plan)
        return f"{minuend} against {subtrahend}"
    if isinstance(requirement, SumOfRequirement):
        left = measure_of(plan.requirement(requirement.left.input_id), plan)
        right = measure_of(plan.requirement(requirement.right.input_id), plan)
        return f"{left} plus {right}"
    if isinstance(requirement, ShareOfRequirement | QuotientRequirement):
        return _divided(requirement, plan, measure_of)
    if isinstance(requirement, JoinRequirement):
        left = measure_of(plan.requirement(requirement.left_id), plan)
        right = measure_of(plan.requirement(requirement.right_id), plan)
        return f"{left} joined with {right}"
    raise AssertionError(f"unhandled requirement kind: {requirement!r}")


# The scope axes whose choice settles what a dataset's measure counts: the
# basis it is counted on and the sector codes it covers.
_MEASURE_AXES = frozenset({"measure_basis", "sector"})


def _dataset_measure(requirement: DatasetRequirement, plan: Plan) -> str:
    """The measure `requirement` fetches, in words.

    The planner's `measure`, unless a scope decision the requirement cites
    settles its basis or its sector and the compiled plan names the source.
    Then the words are the source's `measure_label`, as `_label_dataset`
    names the retrieval, which states the basis the source counts, followed
    by the sector option the sector decision chose. The planner wrote its
    words for the source it pinned, and a switch on the plan card re-pins
    the requirement in code (`harness.graph.nodes.switch`), as an input put on its
    calculation's basis is (`harness.agents.planner.submit.alignment.bases`), so only
    Search's words follow every pin.
    """
    governor = {
        axis: decision
        for axis, decision in governing(requirement, plan).items()
        if axis in _MEASURE_AXES
    }
    source = selected_source(requirement.id, plan)
    if not governor or source is None or source.measure_label is None:
        return requirement.measure
    sector = governor.get("sector")
    return f"{source.measure_label} for {sector.chosen}" if sector else source.measure_label


def governing(requirement: DatasetRequirement, plan: Plan) -> dict[str, Decision]:
    """The scope decisions `requirement` cites, by the axis each settles."""
    return {
        decision.scope.axis: decision
        for decision in plan.decisions
        if decision.scope is not None and decision.slot in requirement.decision_ids
    }


def _divided(
    requirement: ShareOfRequirement | QuotientRequirement,
    plan: Plan,
    name: typing.Callable[[EvidenceRequirement, Plan], str],
) -> str:
    """A share or a quotient in words, each side named by `name`.

    A share names its numerator alone; a quotient names both measures.
    """
    numerator = name(plan.requirement(requirement.numerator.input_id), plan)
    if isinstance(requirement, ShareOfRequirement):
        return f"share of {numerator}"
    denominator = name(plan.requirement(requirement.denominator.input_id), plan)
    return f"{numerator} divided by {denominator}"


def _ranked_value(requirement: EvidenceRequirement, plan: Plan) -> str:
    """What the frame `requirement` produces holds, in words, which a rank orders by.

    `measure_of` names the measure a value is a reading of; this names the
    value after each transform, in the words that transform's own sentence
    uses: "the total of ODA", "the change in ODA from 2016 to 2020", "share
    of ODA", "ODA divided by population". A filter keeps its input's values. A rank keeps them too, or
    their reduction when it states one, since the planner refuses a rank
    over rank positions; a rank's own label and sentence name the value it
    orders by through this. A comparison and a join feed nothing.
    """
    if isinstance(requirement, FilterRequirement):
        return _ranked_value(plan.requirement(requirement.input_id), plan)
    if isinstance(requirement, (AggregateRequirement, RankRequirement)):
        upstream = _ranked_value(plan.requirement(requirement.input_id), plan)
        # A total of totals is one total.
        if requirement.reduction is None or (
            requirement.reduction is Reduction.SUM and upstream.startswith("the total of ")
        ):
            return upstream
        if (
            isinstance(requirement, RankRequirement)
            and requirement.reduction is Reduction.MEAN
            and not requirement.per_period
            and (
                requirement.window_start is None
                or requirement.window_start != requirement.window_end
            )
        ):
            upstream = f"each year's {upstream.removeprefix('the ')}"
        name = reduced_name(requirement.reduction, upstream, joined=" of ")
        return f"the {name}{without_words(requirement)}"
    if isinstance(requirement, GrowthRequirement):
        upstream = _ranked_value(plan.requirement(requirement.input_id), plan)
        change = "percentage change" if requirement.change is GrowthChange.RELATIVE else "change"
        return (
            f"the {change} in {upstream} from {requirement.window_start} to "
            f"{requirement.window_end}{following(requirement.rolling)}"
        )
    if isinstance(requirement, ShareOfRequirement | QuotientRequirement):
        return _divided(requirement, plan, _ranked_value)
    return measure_of(requirement, plan)


def axis_role(requirement: RankRequirement, plan: Plan) -> str | None:
    """The role a rank's axis names: the stated axis, or the sole role its entities or
    `across` carry when the axis is left to infer from a single-role input."""
    if requirement.axis is not None:
        return requirement.axis
    datasets = [covered(dataset, plan) for dataset in datasets_of(requirement, plan)]
    roles = sorted(
        {entity.role for dataset in datasets for entity in dataset.entities if entity.role}
        | {word for dataset in datasets for word in dataset.across}
    )
    return roles[0] if len(roles) == 1 else None


def axis_word(requirement: RankRequirement, plan: Plan, *, plural: bool = True) -> str:
    """What a rank's axis names, in words: its role, in the plural when `plural` holds and
    the singular otherwise, or "entities" (or "entity") when it has none. A place axis a
    filter has kept one level of names that level: "countries", "continents"."""
    role = place_level_word(requirement, plan) or axis_role(requirement, plan)
    if role is None:
        return "entities" if plural else "entity"
    return pluralize(role) if plural else singular(role)


def place_level_word(requirement: RankRequirement, plan: Plan) -> str | None:
    """The level a filter keeps on a rank's place axis, in words, or `None` when no filter
    keeps one or the axis is not the place."""
    role = axis_role(requirement, plan)
    level = kept_level(plan.requirement(requirement.input_id), plan)
    if level is None or role is None or across_party(role) != "place":
        return None
    return level_noun(level)


def kept_phrase(requirement: RankRequirement, limit: int, plan: Plan) -> str:
    """The entities a rank's `limit` keeps, in words: "the top 10 donors" or "the bottom debtor"."""
    noun = axis_word(requirement, plan, plural=limit > 1)
    return f"{limit_phrase(requirement.direction, limit)} {noun}"


def _label_dataset(requirement: DatasetRequirement, plan: Plan) -> str:
    """The retrieval named by what it fetches and for whom.

    A compiled plan names its selected source, as `_sentence_dataset` does:
    the source's `measure_label` and the parties it holds (`parties`),
    since the requirement's `measure` and `across` are the planner's words
    for what it asked: "every recipient" over a source of 50 countries.
    Before compile, or where the source states no label or count, the label
    keeps the requirement's words.
    """
    source = selected_source(requirement.id, plan)
    measure = requirement.measure
    if source is not None and source.measure_label is not None:
        measure = source.measure_label
    return f"Fetch {measure}{for_clause(parties(requirement, plan))}"


def side_groups(source: SelectedSource | None) -> list[tuple[str, str]]:
    """Each named set `source` binds on a side of the flow (`SelectedSource.groups`),
    as that side and the set's label, in the source's order; empty without a
    source. The plan card names a side its parties leave empty by it (`who`,
    `parties`)."""
    return [
        (side, group.label)
        for group in (source.groups if source is not None else ())
        if (side := flow_side(group.role)) is not None
    ]


def for_clause(parties: str) -> str:
    """The clause naming who a retrieval covers, `parties` after "for"; empty where
    `parties` is, as for a whole that names no party (`entities_phrase`)."""
    return f" for {parties}" if parties else ""


def parties(requirement: DatasetRequirement, plan: Plan, *, level: PlaceType | None = None) -> str:
    """Who `requirement` retrieves, in words, as its selected source holds them.

    The requirement's entities, then each `across` word: one on the side of
    a flow where the source binds a named set (`SelectedSource.groups`)
    reads as the set's label, since a source bound to the total for official
    donors (DAC) holds those donors and not every donor, and any other with
    how many members the source holds on its axis (`population_count`), as
    `entities_phrase` writes it, a place word with the `level` a filter
    keeps. A set on a side no `across` word covers is left unsaid, as the
    requirement leaves it. Before compile the requirement's own words.
    """
    requirement = covered(requirement, plan)
    sides = {across_party(word) for word in requirement.across}
    source = selected_source(requirement.id, plan)
    groups = [(side, label) for side, label in side_groups(source) if side in sides]
    entities = [*requirement.entities, *(Entity(name=label) for _, label in groups)]
    grouped = {side for side, _ in groups}
    across = tuple(word for word in requirement.across if across_party(word) not in grouped)
    counts = {
        word: count
        for word in across
        if (count := population_count(requirement, word, plan)) is not None
    }
    return entities_phrase(entities, across=across, level=level, member_counts=counts)


def _label_aggregate(requirement: AggregateRequirement, plan: Plan) -> str:
    upstream = plan.requirement(requirement.input_id)
    name = reduced_name(requirement.reduction, measure_of(upstream, plan))
    group = _group_by_phrase(
        requirement.group_by, by=requirement.by, breakdown=breakdown_of(requirement, plan)
    )
    return f"{name[0].upper()}{name[1:]}{without_words(requirement)} {group}"


def _label_growth(requirement: GrowthRequirement, plan: Plan) -> str:
    upstream = plan.requirement(requirement.input_id)
    return (
        f"Growth in {measure_of(upstream, plan)}, "
        f"{requirement.window_start}-{requirement.window_end}{following(requirement.rolling)}"
    )


def _side_measure(side: RequirementSide, plan: Plan) -> str:
    """What `side` reads, by its measure (`measure_of`), with its entity (`side_named`)."""
    return side_named(side, measure_of(plan.requirement(side.input_id), plan))


def _label_comparison(requirement: ComparisonRequirement, plan: Plan) -> str:
    minuend = _side_measure(requirement.minuend, plan)
    return f"Compare {minuend} to {_side_measure(requirement.subtrahend, plan)}"


def _label_sum_of(requirement: SumOfRequirement, plan: Plan) -> str:
    left = _side_measure(requirement.left, plan)
    return f"Add {left} and {_side_measure(requirement.right, plan)}"


def _label_rank(requirement: RankRequirement, plan: Plan) -> str:
    ranked = (
        axis_word(requirement, plan)
        if requirement.limit is None
        else kept_phrase(requirement, requirement.limit, plan)
    )
    return f"Rank {ranked} by {_ranked_value(requirement, plan)}"


def _per_axis(requirement: ShareOfRequirement | QuotientRequirement) -> str:
    sides = key_phrases(requirement.axis)
    return f" per {joined(sides)}" if sides else ""


def _label_share_of(requirement: ShareOfRequirement, plan: Plan) -> str:
    return f"Share of {_side_measure(requirement.numerator, plan)}{_per_axis(requirement)}"


def _label_quotient_of(requirement: QuotientRequirement, plan: Plan) -> str:
    numerator = _side_measure(requirement.numerator, plan)
    return f"Divide {numerator} by {_side_measure(requirement.denominator, plan)}{_per_axis(requirement)}"


def _label_join(requirement: JoinRequirement, plan: Plan) -> str:
    left = plan.requirement(requirement.left_id)
    right = plan.requirement(requirement.right_id)
    return f"Join {measure_of(left, plan)} with {measure_of(right, plan)}"


def _label_filter(requirement: FilterRequirement, plan: Plan) -> str:
    entity_names = sorted(
        {
            name
            for predicate in requirement.predicates
            if isinstance(predicate, EntityIn | MemberIn)
            for name in predicate.names
        }
    )
    if entity_names:
        return f"Narrow to {', '.join(entity_names)}"
    levels = [p.level for p in requirement.predicates if isinstance(p, PlaceLevel)]
    if levels:
        return f"Keep {pluralize(level_noun(levels[0]))}"
    listed = [p for p in requirement.predicates if isinstance(p, PeriodIn)]
    if listed:
        return f"Keep {listed_years(listed[0], 'and')}"
    if (label := latest_years_label(requirement.predicates)) is not None:
        return label
    upstream = plan.requirement(requirement.input_id)
    return f"Filter {measure_of(upstream, plan)}"


# One builder per `EvidenceRequirement` union member, keyed by the exact
# class. The discriminated union never constructs a subclass, so `type()`
# is an exact lookup. A kind added to the union and left out here fails at
# the `KeyError` below rather than rendering a blank label.
_LABEL_BUILDERS: dict[type, typing.Callable[[typing.Any, Plan], str]] = {
    DatasetRequirement: _label_dataset,
    AggregateRequirement: _label_aggregate,
    GrowthRequirement: _label_growth,
    ComparisonRequirement: _label_comparison,
    SumOfRequirement: _label_sum_of,
    RankRequirement: _label_rank,
    ShareOfRequirement: _label_share_of,
    QuotientRequirement: _label_quotient_of,
    JoinRequirement: _label_join,
    FilterRequirement: _label_filter,
}


def step_label(requirement_id: str, plan: Plan) -> str:
    """The label `step_rows` gives the step of `plan`'s requirement `requirement_id`,
    numbered among namesakes, so no two steps read alike (`_label`)."""
    shown = shown_plan(plan)
    return _label(shown.requirement(requirement_id), shown)


def _label(requirement: EvidenceRequirement, plan: Plan) -> str:
    """A short label naming the work a step does and the entity it does it to.

    Every builder names the requirement's own measure and entities, walking a derived requirement
    back to the dataset requirement it ultimately reads. Two steps can read the same,
    e.g. a total over the top 5 recipients and a total over all of them
    are both "Total ODA by year", so a label the plan's other steps share
    ends in its place among them, "(1)" or "(2)", in the order the plan
    states them. A share_of sentence that quotes a label then names
    exactly one step.
    """
    label = _builder_label(requirement, plan)
    namesakes = [other.id for other in card_order(plan) if _builder_label(other, plan) == label]
    if len(namesakes) == 1:
        return label
    return f"{label} ({namesakes.index(requirement.id) + 1})"


def _builder_label(requirement: EvidenceRequirement, plan: Plan) -> str:
    try:
        builder = _LABEL_BUILDERS[type(requirement)]
    except KeyError:
        raise AssertionError(f"unhandled requirement kind: {requirement!r}") from None
    return builder(requirement, plan)


def card_order(plan: Plan) -> list[EvidenceRequirement]:
    """`plan`'s requirements in the order the plan states them, the order namesakes
    are numbered in (`_concepts`, `_label`).

    One order before and after compile, so a sentence written over the plan
    as proposed (`harness.agents.planner.submit.chain._card_names`) numbers namesakes as the
    compiled card does. The card's rows run in workflow order, so "(2)" can
    sit above "(1)". A number tells namesakes apart and says nothing of position.
    """
    return list(plan.evidence_requirements)


def _sentence_dataset(requirement: DatasetRequirement, plan: Plan) -> str:
    """The retrieval in words, with how it reads a family of StatVars.

    A compiled plan states its selected source's own `sentence`, Search's
    account of what the source holds, since the requirement's `measure`
    and `across` are the planner's words for what it asked, which a source
    over fewer parties does not meet: "every recipient" over a source of 50
    countries. Before compile the requirement is stated in those words. The
    selected source's `describe` definition stays out: for a StatVar it is
    the graph's constraint encoding ("mp=count,pt=Person"), which the
    planner model reads and a user cannot."""
    source = selected_source(requirement.id, plan)
    clauses: list[str] = []
    if requirement.breakdown is not None:
        clauses.append(
            _breakdown_clause(
                requirement.breakdown,
                source,
                left_out_beneath(plan.evidence_requirements).get(requirement.id, ()),
            )
        )
    # A breakdown sums the family within each code, so no reading of its members applies.
    elif source is not None and (reading := _reading_clause(source)):
        clauses.append(reading)
    if source is not None:
        stated = source.sentence.strip()
        if not stated.endswith("."):
            stated += "."
        if requirement.period_end_open:
            clauses.insert(0, _FOLLOWING_YEARS)
        if not clauses:
            return stated
        read = ", ".join(clauses)
        return f"{stated} {read[0].upper()}{read[1:]}."
    stated = covered(requirement, plan)
    parties = entities_phrase(stated.entities, across=stated.across)
    period = f"{requirement.period.start}-{requirement.period.end}" + (
        FOLLOWING if requirement.period_end_open else ""
    )
    return (
        ", ".join([f"Retrieves {requirement.measure}{for_clause(parties)}", period, *clauses]) + "."
    )


def source(
    requirement_id: str, plan: Plan, sources: Mapping[str, SelectedSource] | None
) -> SelectedSource | None:
    """The source the compiled plan retrieves `requirement_id` from
    (`selected_source`), else, for a plan not compiled, the one `sources`
    holds for it (`_pinned_sources`)."""
    source = selected_source(requirement_id, plan)
    if source is None and plan.workflow is None:
        source = (sources or {}).get(requirement_id)
    return source


def selected_source(requirement_id: str, plan: Plan) -> SelectedSource | None:
    """The source the compiled plan retrieves `requirement_id` from, a whole's viewed
    with its part's name facts (`harness.plan.model.plan.compiled_source`).

    `None` before compile (`plan.workflow` unset) or when nothing was bound
    for this requirement.
    """
    return compiled_source(plan, requirement_id)


def population_count(requirement: DatasetRequirement, word: str, plan: Plan) -> int | None:
    """How many members the selected source holds on the axis the `across` word `word` covers.

    `None` before compile, when no source is selected yet, and when
    `harness.pipeline.evidence.entities.open_axes_for` matches `requirement.across` to no
    set of open axes.
    """
    source = selected_source(requirement.id, plan)
    requirement = covered(requirement, plan)
    if source is None or word not in requirement.across:
        return None
    axes = open_axes_for(requirement.across, source.open_entity_axes)
    if isinstance(axes, str):
        return None
    return axes[requirement.across.index(word)].member_count


def _reading_clause(source: SelectedSource) -> str | None:
    """How the retrieval reads `source`'s family of StatVars, or `None` for a source binding one.

    The user reads a StatVar as an indicator, the noun the card attribution
    counts them by. For a source binding every entity, the count is the one
    the answer shows: the members `search` confirmed to hold data at those
    entities in the plan's years (`stat_var_member_count`), the series the
    retrieval holds, as "summed over its 13 indicators". On a source leaving
    an entity axis open (`open_entity_axes`) `search` confirms members at
    probe places on a place axis, and over group totals as well as parties
    on a role axis, so the retrieval can hold other members than it counts.
    Such a source, and one whose confirmed count `search` states as a floor
    or not at all, is counted by the family `served_count` counts, whatever
    its years, as "summed over whichever of its 288 indicators hold data". A
    family the mint splices by years (`splices_components`) is "spliced from"
    its indicators.
    A family without that count, or counted at fewer than two members, is
    named without a count. Says when the reading is the compiler's default
    (`ReadingSetBy.RULE`), so the user knows the plan can be amended to read
    it the other way.

    A family read separately states no clause when it counts one StatVar and
    leaves no axis open: the card names one indicator, and there is
    nothing on it to keep apart. An axis the definition binds is no open one. The retrieval's arguments state the
    reading.
    """
    if source.stat_var_reading is None:
        return None
    count = stat_var_count(source)
    leaves_axis_open = any(not axis.bound for axis in source.open_axes)
    if source.stat_var_reading is StatVarReading.SEPARATE and count == 1 and not leaves_axis_open:
        return None
    summed = source.stat_var_reading is StatVarReading.SUM
    # A spliced family's members serve disjoint years, so its one series is
    # spliced from them (`SelectedSource.splices_components`).
    collapsed = "spliced from" if source.splices_components else "summed over"
    retrieved = (
        source.stat_var_member_count
        if source.stat_var_member_count_exact is not False and not source.open_entity_axes
        else None
    )
    if retrieved is not None and retrieved > 1:
        clause = (
            f"{collapsed} its {retrieved:,} indicators"
            if summed
            else f"kept as {retrieved:,} separate indicators"
        )
    elif retrieved is None and (served := source.served_count or 0) > 1:
        clause = (
            f"{collapsed} whichever of its {served:,} indicators hold data"
            if summed
            else f"kept separate over whichever of its {served:,} indicators hold data"
        )
    else:
        clause = f"{collapsed} its indicators" if summed else "kept as separate indicators"
    return f"{clause} by default" if source.stat_var_reading_set_by is ReadingSetBy.RULE else clause


def _sentence_aggregate(requirement: AggregateRequirement, plan: Plan) -> str:
    sentence = _aggregate_wording(requirement, plan)
    notes = _member_notes(requirement, plan)
    # Aggregates the card labels alike are numbered in the order of those labels (`_label`).
    label = _builder_label(requirement, plan)
    namesakes = [other.id for other in card_order(plan) if _builder_label(other, plan) == label]
    if len(namesakes) == 1:
        return f"{sentence}.{notes}"
    return f"{sentence} ({namesakes.index(requirement.id) + 1}).{notes}"


def _aggregate_wording(requirement: AggregateRequirement, plan: Plan) -> str:
    """`_sentence_aggregate`'s wording before it names its input."""
    measure = measure_of(plan.requirement(requirement.input_id), plan)
    name = reduced_name(requirement.reduction, measure, joined=" of ")
    group = _group_by_phrase(
        requirement.group_by,
        by=requirement.by,
        breakdown=breakdown_of(requirement, plan),
        grouped=True,
    )
    return f"The {name}{without_words(requirement)}, {group}"


def _sentence_growth(requirement: GrowthRequirement, plan: Plan) -> str:
    upstream = plan.requirement(requirement.input_id)
    change_text = (
        "a percentage change"
        if requirement.change is GrowthChange.RELATIVE
        else "an absolute change, in the input's own unit"
    )
    return (
        f"The change in {measure_of(upstream, plan)} from {requirement.window_start} to "
        f"{requirement.window_end}{following(requirement.rolling)}, read as {change_text}."
    )


def _sentence_comparison(requirement: ComparisonRequirement, plan: Plan) -> str:
    minuend = _side_measure(requirement.minuend, plan)
    return (
        f"{minuend[:1].upper()}{minuend[1:]} minus {_side_measure(requirement.subtrahend, plan)}, "
        "at every period the two share."
    )


def _sentence_sum_of(requirement: SumOfRequirement, plan: Plan) -> str:
    left = plan.requirement(requirement.left.input_id)
    right = plan.requirement(requirement.right.input_id)
    return (
        f"Adds {measure_of(left, plan)} and {measure_of(right, plan)} for each year both "
        "report; years one side lacks are left out."
    )


def _sentence_rank(requirement: RankRequirement, plan: Plan) -> str:
    role = axis_role(requirement, plan)
    datasets = datasets_of(requirement, plan)
    covering = next(
        (dataset for dataset in datasets if role is not None and role in dataset.across),
        None,
    )
    # A breakdown's codes are every code the source holds at its level, uncounted.
    by_breakdown = any(
        dataset.breakdown is not None and dataset.breakdown.dimension.value == role
        for dataset in datasets
    )
    # The source counts every place on a place axis, so a level kept from it
    # is named without a count.
    level = place_level_word(requirement, plan)
    # `Plan` validation refuses a rank stating no `among`.
    assert requirement.among is not None
    among_text = among_phrase(
        requirement.among,
        across=(level or role) if covering is not None or by_breakdown else None,
        member_count=(
            population_count(covering, role, plan)
            if covering is not None and role is not None and level is None
            else None
        ),
    )
    # A one-year window holds one row per entity, so it has nothing to collapse.
    one_year = requirement.window_start is not None and (
        requirement.window_start == requirement.window_end
    )
    per_period_text = (
        f"ranks {requirement.window_start}{following(requirement.rolling)}"
        if one_year and not requirement.per_period
        else per_period_phrase(requirement.per_period, limited=requirement.limit is not None)
    )
    sentence = f"Ranks by {_ranked_value(requirement, plan)}: {among_text}; {per_period_text}"
    if requirement.limit is None:
        return f"{sentence}."
    kept = kept_phrase(requirement, requirement.limit, plan)
    if requirement.per_period:
        kept += " in each period"
    return f"{sentence}; keeps {kept}, {shared_place_phrase(requirement.limit)}."


def _sentence_share_of(requirement: ShareOfRequirement, plan: Plan) -> str:
    """The share in words, which say where it is one of two totals over the years, each a total or
    a ranking that sums them: the average of each year's share, which a ranking can order by
    (`_ranked_value`), is another figure."""
    sides = [plan.requirement(s.input_id) for s in (requirement.numerator, requirement.denominator)]
    totals = all(
        isinstance(side, AggregateRequirement | RankRequirement)
        and side.reduction is Reduction.SUM
        and not (
            GroupBy.PERIOD in side.group_by
            if isinstance(side, AggregateRequirement)
            else side.per_period
        )
        and any(read.period.start != read.period.end for read in datasets_of(side, plan))
        for side in sides
    )
    added = " Each side is added up over the years first." if totals else ""
    return f"{_share_words(requirement, plan)}{added}"


def _share_words(requirement: ShareOfRequirement, plan: Plan) -> str:
    numerator = plan.requirement(requirement.numerator.input_id)
    measure = measure_of(numerator, plan)
    denominator = plan.requirement(requirement.denominator.input_id)
    if requirement.axis is not None:
        narrowing = narrowing_step(denominator, plan)
        divisor = measure_of(denominator, plan)
        scope_text = denominator_scope_phrase(
            requirement.denominator_scope,
            measure=divisor,
            step=_label(denominator, plan),
            narrowed_by=None if narrowing is None else _label(narrowing, plan),
            entity=requirement.denominator.entity,
            own="total" if divisor == measure else divisor,
        )
        return f"Share of {measure}{_per_axis(requirement)}, {scope_text}."
    divisor = measure_of(denominator, plan)
    # An un-keyed share holds no role dimension, so its shape is per year or one figure.
    per_year = "year" in kept_words(frame_shapes(plan)[requirement.id], plan)
    shape = "for each year" if per_year else "as one figure overall"
    total = "each year's total" if per_year else "one total"
    # A denominator narrowed to fewer members than its sources hold names the
    # step that narrows it, whose own line states the filter or limit, in
    # place of the parties its sources hold. A filter keeping a level of place
    # is named by that level.
    narrowing = narrowing_step(denominator, plan)
    if narrowing is not None and not (
        isinstance(narrowing, FilterRequirement)
        and all(
            isinstance(p, PeriodThreshold | PeriodIn | PlaceLevel) for p in narrowing.predicates
        )
    ):
        return (
            f"Share of {measure} {shape}, divided by {total} of {divisor} "
            f"over the rows {quoted_value(_label(narrowing, plan), cap=False)} keeps."
        )
    # A pooled share over a frame that names no place reads one level of it, which
    # the denominator's level filter keeps.
    level = kept_level(denominator, plan)
    party_words = "; ".join(
        dict.fromkeys(
            named
            for dataset in datasets_of(denominator, plan)
            if (named := parties(dataset, plan, level=level))
        )
    )
    divisor = _measure_alone(denominator, plan)
    whole = f"each year's total of {divisor}" if per_year else divisor
    held = f" ({party_words})" if party_words else ""
    left_out = f" {clause}" if (clause := left_out_clause(denominator, plan)) else ""
    return f"Share of {measure} {shape}, divided by {whole}{held}{left_out}."


def divided_by_named(requirement: ShareOfRequirement | QuotientRequirement, plan: Plan) -> str:
    """The parties whose one total every key of `requirement` divides by, where a filter names
    them, as the words after what it divides by."""
    narrowing = narrowing_step(plan.requirement(requirement.denominator.input_id), plan)
    if isinstance(requirement, ShareOfRequirement):
        matched = requirement.denominator_scope is not DenominatorScope.POOLED
    else:
        matched = requirement.denominator_axis is not None
    if matched or not isinstance(narrowing, FilterRequirement):
        return ""
    names = [n for p in narrowing.predicates if isinstance(p, EntityIn) for n in p.names]
    return f" of {joined(names)}" if names else ""


def _sentence_quotient_of(requirement: QuotientRequirement, plan: Plan) -> str:
    """The quotient in words, naming each side by its measure.

    A keyed quotient says whose denominator each entity divides by: its own
    counterpart when the requirement states `denominator_axis`, else the
    denominator's one total.
    """
    numerator = measure_of(plan.requirement(requirement.numerator.input_id), plan)
    denominator = measure_of(plan.requirement(requirement.denominator.input_id), plan)
    if requirement.axis is None:
        sentence = f"{numerator} divided by {denominator}"
    else:
        own = "its own " if requirement.denominator_axis is not None else ""
        sentence = f"{numerator}{_per_axis(requirement)}, each divided by {own}{denominator}"
        sentence += divided_by_named(requirement, plan)
    # `str.capitalize` would lower the rest of an acronym such as "GDP".
    return f"{sentence[0].upper()}{sentence[1:]}, at each period both report."


def _sentence_join(requirement: JoinRequirement, plan: Plan) -> str:
    left = plan.requirement(requirement.left_id)
    right = plan.requirement(requirement.right_id)
    return (
        f"Joins {measure_of(left, plan)} with {measure_of(right, plan)} on the periods "
        "and entities they share."
    )


def _sentence_filter(requirement: FilterRequirement, plan: Plan) -> str:
    notes = _member_notes(requirement, plan)
    return f"Keeps rows where {_predicates_phrase(requirement.predicates)}.{notes}"


# One builder per `EvidenceRequirement` union member, the same discipline
# `_LABEL_BUILDERS` uses.
_SENTENCE_BUILDERS: dict[type, typing.Callable[[typing.Any, Plan], str]] = {
    DatasetRequirement: _sentence_dataset,
    AggregateRequirement: _sentence_aggregate,
    GrowthRequirement: _sentence_growth,
    ComparisonRequirement: _sentence_comparison,
    SumOfRequirement: _sentence_sum_of,
    RankRequirement: _sentence_rank,
    ShareOfRequirement: _sentence_share_of,
    QuotientRequirement: _sentence_quotient_of,
    JoinRequirement: _sentence_join,
    FilterRequirement: _sentence_filter,
}


def sentence(requirement: EvidenceRequirement, plan: Plan) -> str:
    """One prose sentence stating what approving `requirement` approves.

    A rank sentence states `among`, `per_period` and any `limit`. A keyed share_of
    sentence states `axis` and `denominator_scope`, and a keyed quotient_of sentence
    `axis` and whose denominator each entity divides by. These are population and
    series-shape claims a person reads in words rather than inferring from a
    field name, worded by `harness.plan.model.phrasing`.
    """
    try:
        builder = _SENTENCE_BUILDERS[type(requirement)]
    except KeyError:
        raise AssertionError(f"unhandled requirement kind: {requirement!r}") from None
    return builder(requirement, plan)
