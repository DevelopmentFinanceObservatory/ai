"""The plan text limits and cutting, the authored-text readers, the restatement record, and the read and searched source saves."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, cast

from harness.plan.model.requirements import (
    MAX_PLAN_REQUIREMENTS,
    AggregateRequirement,
    HistorySplit,
    JoinRequirement,
    UnsupportedPlanError,
    origin_of,
    reached,
    reject_repeats,
    rolling_groups,
)
from harness.plan.shapes.roles import aggregated, joined
from harness.plan.shapes.rules import FrameShape, ShapeVerb, role_named
from harness.plan.shapes.rules import rejects as shape_rejects
from harness.plan.terms.records import (
    GroupBy,
    Identifier,
    RequirementRefusedError,
    RollingPlanError,
    SideReadWholeError,
    StrictModel,
    Year,
)

# The model writes at most `MAX_PLAN_REQUIREMENTS`. Sums of wholes add at most half as many, history
# copies at most double these, and party copies add at most `MAX_PLAN_REQUIREMENTS`. `share_split`
# then copies each at most once, so a share always has room for its copies.
MAX_SHARE_COPIES = 4 * MAX_PLAN_REQUIREMENTS
MAX_HELD_REQUIREMENTS = 2 * MAX_SHARE_COPIES
MAX_ASK_CHARS = 300

# These limits are in the JSON schema, so the model reads them, and a plan over one comes back to it
# as invalid. They multiply through the nesting (a decision's `fixes` can list fifty entities), so
# `MAX_PLAN_RECORD_CHARS` bounds the plan as a whole.
MAX_QUESTION_CHARS = 2_000

# The most characters `MODEL_AUTHORED` may serialise to, as compact JSON with non-ASCII left as
# written. The brief renders these fields in full in the same encoding, so this bounds its plan
# section. The compiler's and `approve`'s fields do not count, so a compiled plan re-validates
# however large its workflow.
MAX_PLAN_RECORD_CHARS = 16_000

# Lets a reader tell a cut from a short text.
CUT_MARKER = "[cut]"


def cut_user_text(text: str, cap: int) -> str:
    """Cut `text` to at most `cap` characters, `CUT_MARKER` included.

    For text the user wrote, where refusing it would end the turn over its length.
    """
    if len(text) <= cap:
        return text
    return (text[: max(cap - len(CUT_MARKER), 0)] + CUT_MARKER)[:cap]


def truncate(text: str, cap: int) -> str:
    """Cut `text` to at most `cap` characters, the ending "…" included, for a positive `cap`.

    `cut_user_text` is the one for the user's words.
    """
    return text if len(text) <= cap else text[: cap - 1] + "…"


def check_asks_across_years(asks: Sequence[str], numbers: Sequence[int]) -> None:
    if unlisted := sorted(set(numbers) - set(range(len(asks)))):
        raise ValueError(
            f"the brief lists {len(asks)} asks; no ask {unlisted!r} to put across years"
        )
    reject_repeats([str(number) for number in numbers], what="ask across years")


READER_PHRASES = {
    "aggregate": "a total or other summary",
    "growth": "a growth rate",
    "rank": "a ranking",
    "share_of": "a share",
    "quotient_of": "a quotient",
    "sum_of": "a sum",
    "filter": "a filter",
    "comparison": "a comparison",
    "join": "a join",
}
COMBINED_PHRASES = {
    "comparison": "the difference between two series",
    "join": "two series combined",
}


def anchored_over(
    reads: Mapping[str, Iterable[str]], *, rolling: Sequence[str], retrievals: Collection[str]
) -> dict[str, frozenset[str]]:
    """The retrievals over which the newest year each node of `reads` counts from is resolved.

    It is over those the node's whole rolling group reaches, whatever reads them. A node reaching no
    rolling node maps to an empty set.
    """
    found = dict.fromkeys(reads, frozenset[str]())
    for members in rolling_groups(reads, rolling=rolling):
        below = set().union(*(reached(member, reads) for member in members))
        roots = frozenset(below.intersection(retrievals))
        for node in reads:
            if not reached(node, reads).isdisjoint(members):
                found[node] = roots
    return found


def authored_text(
    text: str, origins: Mapping[str, str], *, sums: Collection[str] = frozenset()
) -> str:
    """`text` naming, in place of each id `origins` maps, the requirement it stands for.

    An id is matched only as a whole identifier in prose, so a longer id (`aid_history_2` beside
    `aid_history`) and a path segment or prefixed name (`dc:aid_history`) keep theirs. Where `text`
    names one of `sums` beside its whole, it reads "the sum of" the whole, so the sentence still
    tells the two apart.
    """
    if not origins:
        return text
    copy_id = re.compile(
        "(['\"`]?)" + _identifier_in_prose("|".join(map(re.escape, origins))) + r"\1"
    )
    beside = {
        hidden
        for hidden in sums
        if hidden in origins
        and re.search(_identifier_in_prose(re.escape(origins[hidden])), text) is not None
    }

    def named(match: re.Match[str]) -> str:
        quote, hidden = match[1], match[2]
        name = f"{quote}{origins[hidden]}{quote}"
        return f"the sum of {name}" if hidden in beside else name

    return copy_id.sub(named, text)


def authored_words[T](value: T, origins: Mapping[str, str]) -> T:
    named: Any = value
    if isinstance(value, str):
        named = authored_text(value, origins)
    elif isinstance(value, Mapping):
        named = {key: authored_words(each, origins) for key, each in value.items()}
    elif isinstance(value, list | tuple):
        named = type(value)(authored_words(each, origins) for each in value)
    return cast("T", named)


def _identifier_in_prose(alternatives: str) -> str:
    return rf"(?<![A-Za-z0-9_/.:])({alternatives})(?![A-Za-z0-9_/]|[.:][A-Za-z0-9_])"


def aggregate_shape(
    requirement: AggregateRequirement, input_shape: FrameShape, *, kept_open: Collection[str] = ()
) -> FrameShape:
    by_entity = GroupBy.ENTITY in requirement.group_by
    by_period = GroupBy.PERIOD in requirement.group_by
    by_breakdown = GroupBy.BREAKDOWN in requirement.group_by
    reason = shape_rejects(
        ShapeVerb.AGGREGATE,
        input_shape,
        by_entity=by_entity,
        by_period=by_period,
        by_breakdown=by_breakdown,
        reduction=requirement.reduction,
        by=requirement.by,
        kept_open=kept_open,
    )
    if reason is not None:
        raise RequirementRefusedError(
            f"{requirement.id!r}: {reason}", requirement_ids=[requirement.id]
        )
    shape = aggregated(
        input_shape,
        reduction=requirement.reduction,
        by_entity=by_entity,
        by_period=by_period,
        by_breakdown=by_breakdown,
        by=requirement.by,
        kept_open=kept_open,
        left_out_of=[one.role for one in requirement.without],
        step_id=requirement.id,
    )
    if (fault := _cannot_leave_out(requirement, input_shape)) is not None:
        raise RequirementRefusedError(
            f"{requirement.id!r}: {fault}", requirement_ids=[requirement.id]
        )
    return shape


def _cannot_leave_out(requirement: AggregateRequirement, input_shape: FrameShape) -> str | None:
    for left_out in requirement.without:
        role = role_named(input_shape.roles, left_out.role)
        if role is None or role.single:
            return (
                f"cannot leave out {left_out.name!r}: {requirement.input_id!r} does not hold "
                f"each {left_out.role} apart; read that side member by member"
            )
    return None


def join_shape(requirement: JoinRequirement, shapes_by_id: dict[str, FrameShape]) -> FrameShape:
    left_shape = shapes_by_id[requirement.left_id]
    right_shape = shapes_by_id[requirement.right_id]
    for shape, other in ((left_shape, right_shape), (right_shape, left_shape)):
        reason = shape_rejects(ShapeVerb.JOIN, shape, other=other)
        if reason is not None:
            raise RequirementRefusedError(
                f"{requirement.id!r}: {reason}", requirement_ids=[requirement.id]
            )
    return joined(left_shape, right_shape)


# `declined` is left out, since its count and the cap on each ask bound it.
MODEL_AUTHORED = {"question", "answer_mode", "decisions", "evidence_requirements"}


def serialised_chars(value: Any) -> int:
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False))


# Search lists a range's ends only, so a question names a handful. Past this, the newest are kept.
MAX_NAMED_YEARS = 64

# Ten times the asks one version may list.
MAX_FIRST_SERVED = 60

# Several times above what Search names, at most one per provider scope.
MAX_SCOPE_MENTIONS = 16


class Restatement(StrictModel):
    """One requirement's rolling years, as written and as translation stated them from the data.

    `anchor` is the newest year the data holds that they now count from,
    and `years_from` and `years_to` the years the requirement states that
    follow the newest data, in the order it states them (a window's first
    and last, a filter's predicates), before and after.
    """

    requirement_id: Identifier
    anchor: Year
    years_from: tuple[Year, ...]
    years_to: tuple[Year, ...]


def moved[T: StrictModel](carried: T, *, by: int) -> T:
    """`carried` with each year that follows the newest data moved `by` years, validated again."""
    fields = carried.model_dump()
    if (rolling := fields.get("rolling")) is not None:
        for bound in ("window_start", "window_end"):
            if rolling[bound] is not None:
                fields[bound] += by
    else:
        fields["predicates"] = [
            {**predicate, "year": predicate["year"] + by}
            if predicate.get("rolling") is not None
            else predicate
            for predicate in fields["predicates"]
        ]
    return type(carried).model_validate(fields)


def naming_origins(error: ValueError, split: HistorySplit) -> ValueError:
    """`error`, of the same kind, naming the requirement each copy in it copies."""
    message = authored_text(str(error), split.names(), sums=split.summing())
    if not isinstance(error, RollingPlanError | UnsupportedPlanError | RequirementRefusedError):
        return ValueError(message) if type(error) is ValueError else error
    named = dict.fromkeys(origin_of(split, step_id) for step_id in error.requirement_ids)
    if isinstance(error, RollingPlanError):
        return RollingPlanError(
            error.issue,
            message,
            requirement_ids=list(named),
            fault=error.fault,
            spec_id=error.spec_id,
        )
    if isinstance(error, UnsupportedPlanError):
        return UnsupportedPlanError(error.operation, message, requirement_ids=list(named))
    if isinstance(error, SideReadWholeError):
        return SideReadWholeError(
            message,
            requirement_ids=list(named),
            party=error.party,
            dataset_id=origin_of(split, error.dataset_id),
        )
    return type(error)(message, requirement_ids=list(named))


def patched[T](
    current: tuple[T, ...],
    amended: Sequence[T],
    removed: Sequence[str],
    *,
    key: str,
) -> tuple[T, ...]:
    """Apply `amended`, then `removed`, to `current`, keyed on `key`.

    An amended item keeps its place, so a patch does not reorder the plan. Removing a key that names
    nothing is refused as a mistake to report back.
    """
    order = [getattr(item, key) for item in current]
    by_key: dict[str, T] = {getattr(item, key): item for item in current}
    for item in amended:
        name = getattr(item, key)
        if name not in by_key:
            order.append(name)
        by_key[name] = item
    unknown = sorted(set(removed) - set(by_key))
    if unknown:
        raise ValueError(f"every removed {key} must name one the plan states; unknown: {unknown!r}")
    dropped = set(removed)
    return tuple(by_key[name] for name in order if name not in dropped)
