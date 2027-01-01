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
from harness.plan.terms.records import key_phrases, share_denominator_axis


def keyed_axes(
    step: ShareOfOperation | QuotientOfOperation | ShareOfRequirement | QuotientRequirement,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The role phrases each side of a dividing verb is keyed by: the numerator's, then the
    denominator's.

    A keyed side divides member by member and pools none of the members in its key. A side with no
    phrase is read whole, so it has to be one series. A quotient without a `denominator_axis`
    divides every key by the denominator's one total; a share says which by its scope.
    """
    denominator = step.denominator_axis
    if isinstance(step, ShareOfOperation | ShareOfRequirement):
        denominator = share_denominator_axis(step.axis, denominator, step.denominator_scope)
    return key_phrases(step.axis), key_phrases(denominator)


def roles_apart[R: SideRole](
    step: EvidenceRequirement | Operation, *, output: Sequence[R], inputs: Sequence[Sequence[R]]
) -> tuple[R, ...]:
    """The dimensions `step` reads a row per member of, `output` those of its result and `inputs`
    those of each frame it reads, in order. A retrieval names none, and a filter's predicates are
    not read here.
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
