"""The plan text limits and cutting, the authored-text readers, the restatement record, and the read and searched source saves."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any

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
from harness.plan.shapes.rules import FrameShape, ShapeVerb
from harness.plan.shapes.rules import rejects as shape_rejects
from harness.plan.state.plan_slots import SessionState, aligned_pins, found_sources, pin_sources
from harness.plan.state.standing import (
    FOUND_BY_BLOCK_KEY,
    READ_ROWS_BLOCK_KEY,
    SHOWING_KEYS,
    save_found_sources,
)
from harness.plan.terms.records import GroupBy, Identifier, RollingPlanError, StrictModel, Year

# The most requirements a plan holds: the model writes at most
# `MAX_PLAN_REQUIREMENTS` (`Plan._record_fits_the_size_limit`), `propose_plan`
# adds a sum for at most half of them, since each sums a whole the model wrote
# with its part and a share reading it (`WholeSum`, `_whole_read_fault`), and
# `whole_history_split` copies each of these at most once.
MAX_HELD_REQUIREMENTS = 3 * MAX_PLAN_REQUIREMENTS
MAX_ASK_CHARS = 300

# Length limits on the plan's free text, and count limits on its collections.
# Each rides on the JSON schema as `maxLength` or `maxItems`, so the model reads
# it from the declaration. Each sits
# several times above the longest value in the plans the translator eval set
# (`services/harness/tests/fixtures/plan/harness-translator-v1.evalset.json`)
# records, and every one of those plans validates. A plan a limit refuses comes
# back to the model as an invalid plan naming the field, without spending a
# proposal round. The entity limits sit in `harness.plan.terms.records` beside `EntityIn`,
# which shares them. Per-field limits multiply through the nesting (a decision's
# `fixes` can list fifty entities and eight predicates of fifty names), so
# `MAX_PLAN_RECORD_CHARS` below bounds the plan as a whole.
#
# The question limit sits well above a question a person types. `Plan.question`
# restates the user's, and `cut_user_text` shortens a longer one before it
# reaches a plan or the brief.
MAX_QUESTION_CHARS = 2_000

# The most characters the model-authored part of one plan may serialise to: its
# `question`, `decisions` and `evidence_requirements`, as compact JSON with
# non-ASCII characters left as written. The count is raw characters, which is
# what `harness.agents.host.adapter` renders: free text as it is, and entities,
# predicates and a decision's `fixes` as JSON in the same encoding. The brief
# renders these fields in full, so this is what bounds the plan section to this
# many characters plus the render's own line framing. The largest plan in the
# eval sets serialises to 2,244 characters and the nine-requirement plan
# `tests/agents/host/test_context_budget.py` sizes the brief from to 7,992; the limit is 7
# times the first and twice the second. `translation`, `workflow`,
# `approved_revision` and `approved_at` are the compiler's and `approve`'s, and
# do not count, so a compiled plan re-validates however large its workflow.
MAX_PLAN_RECORD_CHARS = 16_000

# What `cut_user_text` ends a cut text with, so a reader of the result can tell
# a cut from a short text.
CUT_MARKER = "[cut]"


def cut_user_text(text: str, cap: int) -> str:
    """Return `text` when it is at most `cap` characters, else a prefix of it ending in `CUT_MARKER`.

    The result is never longer than `cap`. For text the user wrote and a
    bounded field or a prompt line has to carry, where refusing it would
    end the turn over its length.
    """
    if len(text) <= cap:
        return text
    return (text[: max(cap - len(CUT_MARKER), 0)] + CUT_MARKER)[:cap]


def truncate(text: str, cap: int) -> str:
    """Return `text` when it is at most `cap` characters, else a prefix of it ending in "…".

    The ellipsis is inside `cap`, so for a positive `cap` the result is never
    longer than `cap`, and every caller passes a positive constant. Use it for
    text the harness renders for a model, such as a candidate's label or a
    decision's prose. `cut_user_text` marks a cut of the user's own words.
    """
    return text if len(text) <= cap else text[: cap - 1] + "…"


def check_asks_across_years(asks: Sequence[str], numbers: Sequence[int]) -> None:
    """Reject a plan whose across-years asks name an ask the brief does not list, or one twice."""
    if unlisted := sorted(set(numbers) - set(range(len(asks)))):
        raise ValueError(
            f"the brief lists {len(asks)} asks; no ask {unlisted!r} to put across years"
        )
    reject_repeats([str(number) for number in numbers], what="ask across years")


# How a calculation reading a comparison or a join is named to the user.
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
    """The retrievals each node of `reads` has the newest year it counts from resolved over.

    A node counts from the newest year of the one group of `rolling` it
    reaches (`rolling_groups`), and the run resolves that year over the
    retrievals the group's members reach, whatever reads them beside or
    above (`harness.pipeline.compilation.rolling.anchor_groups`). A node reaching no rolling
    node maps to an empty set.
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
    """`text` naming, in place of each copy `origins` maps, the requirement it copies.

    `origins` maps each copy's id to its origin's (`copy_origins`,
    `HistorySplit.names`), and each aggregate `propose_plan` added to sum a
    whole to the whole (`sum_origins`). Each copy id is matched as a whole identifier in
    prose, so an id the model wrote that only starts with one
    (`aid_history_2` beside `aid_history`) keeps its name, and so does a ref
    holding one: a path or dcid segment (`dc/topic/aid_history`,
    `/aid_history.csv`) or a prefixed name (`dc:aid_history`), where a `/`,
    `.` or `:` joins it to another identifier character or a `/` follows.
    `sums` are the ids of `origins` that sum their whole (`HistorySplit.summing`).
    Where `text` names one of them beside its whole, it reads "the sum of" the
    whole, inside the quotes around the id, so the sentence still tells the
    two apart.
    Outward text built on the split plan reads through it: the refusals its
    rules raise (`Plan`'s validation), the referrals the translator hands
    back (`harness.agents.planner.translate.tool.authored_answer`), and the prose of what a run
    reports (`harness.graph.nodes.plan_done.authored_report`).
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


def _identifier_in_prose(alternatives: str) -> str:
    """A pattern matching one of `alternatives` as a whole identifier in prose, in a
    group of its own, as `authored_text` reads ids."""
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
        kept_open=kept_open,
    )
    if reason is not None:
        raise ValueError(f"{requirement.id!r}: {reason}")
    return aggregated(
        input_shape,
        reduction=requirement.reduction,
        by_entity=by_entity,
        by_period=by_period,
        by_breakdown=by_breakdown,
        kept_open=kept_open,
        step_id=requirement.id,
    )


def join_shape(requirement: JoinRequirement, shapes_by_id: dict[str, FrameShape]) -> FrameShape:
    left_shape = shapes_by_id[requirement.left_id]
    right_shape = shapes_by_id[requirement.right_id]
    for shape, other in ((left_shape, right_shape), (right_shape, left_shape)):
        reason = shape_rejects(ShapeVerb.JOIN, shape, other=other)
        if reason is not None:
            raise ValueError(f"{requirement.id!r}: {reason}")
    return joined(left_shape, right_shape)


# The `Plan` fields a model writes, which the size limit counts. `declined` is
# left out: one decline per `UnsupportedOperation`, each ask capped at
# `MAX_DECLINE_ASK_CHARS`, bounds it on its own.
MODEL_AUTHORED = {"question", "answer_mode", "decisions", "evidence_requirements"}


def serialised_chars(value: Any) -> int:
    """Characters of `value` as compact JSON with non-ASCII left as written, as
    the adapter renders it."""
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False))


# The most calendar years a plan holds as the user's words name them
# (`Plan.named_years`). Search lists a range's ends only, so a question names a
# handful. Past this, the newest are kept (`harness.pipeline.stated_scope.turn_licence`).
MAX_NAMED_YEARS = 64

# The most provider options one turn's words are read to name. Search names at most
# one per provider scope, four today; the limit sits several times above that.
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
    """`carried`, a rolling requirement or the operation carrying one out, with each year that follows the newest data moved `by` years, validated again.

    A growth or a rank states `rolling` beside its window, and a filter on
    each period predicate.
    """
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
    """`error` naming, in its text and its requirements, the requirement each copy among them copies.

    The rules over the requirements as they run raise a `RollingPlanError`,
    an `UnsupportedPlanError` or a plain `ValueError`
    (`_check_requirement_graph`). Each comes back as its own kind.
    """
    message = authored_text(str(error), split.names(), sums=split.summing())
    if isinstance(error, RollingPlanError):
        named = dict.fromkeys(origin_of(split, step_id) for step_id in error.requirement_ids)
        return RollingPlanError(
            error.issue,
            message,
            requirement_ids=list(named),
            fault=error.fault,
            spec_id=error.spec_id,
        )
    if isinstance(error, UnsupportedPlanError):
        return UnsupportedPlanError(error.operation, message)
    if type(error) is ValueError:
        return ValueError(message)
    return error


def patched[T](
    current: tuple[T, ...],
    amended: Sequence[T],
    removed: Sequence[str],
    *,
    key: str,
) -> tuple[T, ...]:
    """Apply `amended` and `removed` to `current`, keyed on `key` in that order.

    An item in `amended` whose key `current` already holds replaces the item in
    place, so a patch that changes one field of one decision does not reorder
    the plan. One whose key is new is appended. Removal is applied after the
    replaces and additions, and a removal naming a key the patch has just
    added removes that item too. A removal naming no key at all is refused. A
    slot or id that names nothing is a mistake to report back, not a silently
    ignored line in the patch.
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


def save_read_sources(state: SessionState, blocks: Mapping[str, Mapping[str, Any]]) -> None:
    """Hold `blocks`, by spec_id, the blocks a scope read or the price gate answered
    with no words of its own, beside the found sources' blocks already held
    (`save_found_sources`).

    Each block carries the rows (`_bound_refs`) of the block on record it was read
    from. Rows no discovery search recorded are marked (`READ_ROWS_BLOCK_KEY`):
    those of a block the planner was shown, a compile or this turn's search, and
    any other than those of the unmarked found block held for the spec_id. A block
    that carries the marker keeps it. A block holding the rows of a found block a
    search stamped (`FOUND_BY_BLOCK_KEY`), or of one stored before blocks were
    marked, holds a search's rows and is written unmarked, so a later search
    replaces them (`save_searched_sources`).
    """
    found = found_sources(state)
    shown = pin_sources(state)
    compiled = {pin.spec_id for pin in aligned_pins(state) if pin.block is not None}
    written: dict[str, Mapping[str, Any]] = {}
    for spec_id, block in blocks.items():
        prior = found.get(spec_id)
        searched = (
            spec_id not in shown
            and spec_id not in compiled
            and prior is not None
            and not prior.get(READ_ROWS_BLOCK_KEY)
            and block.get("_bound_refs") == prior.get("_bound_refs")
        )
        written[spec_id] = (
            block
            if not block.get("_bound_refs") or FOUND_BY_BLOCK_KEY in block or searched
            else {**block, READ_ROWS_BLOCK_KEY: True}
        )
    save_found_sources(state, written)


def save_searched_sources(
    state: SessionState, blocks: Mapping[str, Mapping[str, Any]], *, revision: str
) -> None:
    """Hold `blocks`, by spec_id, the blocks a discovery search for the draft
    `revision` found, beside the found sources' blocks already held (`with_blocks`).

    Each is stamped with `revision` (`FOUND_BY_BLOCK_KEY`). A held block whose
    rows no discovery search recorded (`READ_ROWS_BLOCK_KEY`) keeps them, its
    source mentions and its marker: no record holds them, and whether a sibling
    search for the draft is on record yet would otherwise decide which rows it
    holds. Every other held block is replaced, a search's or one stored before
    blocks were marked: its rows are a search's, which the discovery log holds
    (`harness.pipeline.translation.discovery.log.DiscoveryLog`), and admission reads the block's
    rows for the words the user last used.
    """
    held = found_sources(state)
    written: dict[str, Mapping[str, Any]] = {}
    for spec_id, block in blocks.items():
        prior = held.get(spec_id)
        if prior is not None and prior.get("_bound_refs") and prior.get(READ_ROWS_BLOCK_KEY):
            written[spec_id] = {
                **{key: value for key, value in block.items() if key not in SHOWING_KEYS},
                **{key: prior[key] for key in SHOWING_KEYS if key in prior},
            }
        else:
            written[spec_id] = {**block, FOUND_BY_BLOCK_KEY: revision}
    save_found_sources(state, written)
