"""The role dimensions a step reads a row per member of, for a requirement and for the
operation that carries it out."""

from __future__ import annotations

from collections.abc import Sequence

from harness.plan.model.requirements import (
    DatasetRequirement,
    EvidenceRequirement,
    FilterRequirement,
    JoinRequirement,
    QuotientRequirement,
    ShareOfRequirement,
)
from harness.plan.shapes.rules import SideRole, join_key_pairs, roles_keyed
from harness.plan.terms.operations import (
    FilterOperation,
    JoinOperation,
    Operation,
    QuotientOfOperation,
    RetrieveOperation,
    ShareOfOperation,
)
from harness.plan.terms.records import DenominatorScope, key_phrases


def keyed_axes(
    step: ShareOfOperation | QuotientOfOperation | ShareOfRequirement | QuotientRequirement,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The role phrases each side of a dividing verb is keyed by: the numerator's, then the denominator's.

    A keyed side holds one series per member of each column its phrases name
    and divides member by member, so it reads every member of those columns and
    pools none of them: several named entities there, an open axis, or
    members the requirement does not name are each one row of the result. On
    every other column the side is a whole side like any other. No phrase is a
    side read whole on every column, which has to be one series.

    Both verbs key the numerator by `axis`. A quotient keys its denominator
    by `denominator_axis`, the denominator's own phrase for the same
    entities; without one, every key divides by the denominator's one total.
    A share keys its denominator by `axis` when it divides `per_axis`; a
    `pooled` share divides every key by one total.
    """
    if isinstance(step, QuotientOfOperation | QuotientRequirement):
        return key_phrases(step.axis), key_phrases(step.denominator_axis)
    per_axis = step.denominator_scope is DenominatorScope.PER_AXIS
    axes = key_phrases(step.axis)
    return axes, axes if per_axis else ()


def roles_apart[R: SideRole](
    step: EvidenceRequirement | Operation, *, output: Sequence[R], inputs: Sequence[Sequence[R]]
) -> tuple[R, ...]:
    """The dimensions `step` reads a row per member of, `output` those of its result and
    `inputs` those of each frame it reads, in order.

    An aggregate, a growth, a rank, a share, and a quotient each keep in their result every
    dimension they name in their input. A share or a quotient dividing member by member
    names its denominator's key too, and a join the key of each side. A comparison and a sum
    of two sides have no dimension in their result. A retrieval names none, and a filter only
    the ones its predicates state, which are not read here.
    """
    if isinstance(
        step, DatasetRequirement | RetrieveOperation | FilterRequirement | FilterOperation
    ):
        return ()
    if isinstance(step, JoinRequirement | JoinOperation):
        left, right = inputs
        return tuple(role for pair in join_key_pairs(left, right) for role in pair)
    if isinstance(
        step, ShareOfRequirement | QuotientRequirement | ShareOfOperation | QuotientOfOperation
    ):
        _, axes = keyed_axes(step)
        return (*output, *roles_keyed(inputs[1], axes))
    return tuple(output)
