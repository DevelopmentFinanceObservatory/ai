"""The plan validation errors for unaccounted asks, uncited decisions and dropped roles, with `AnswerMode` and `WholeSum`."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import NamedTuple

from harness.plan.terms.records import Identifier, StrictModel, TitlelessEnum


class WholeSum(StrictModel):
    """The aggregate `propose_plan` added to sum the side a whole leaves open.

    A whole (`DatasetRequirement.whole_of`) reads its part with one side of
    the flow taken over every party there. Search compiles it either binding
    that side to one total, as DAC2a binds developing countries, or leaving
    it open with one row per party, as the CRS does over every donor. Where
    it is left open, `propose_plan` adds an aggregate summing it by period
    (`whole_sum`), which every reader of the whole reads in its place
    (`with_whole_sums`). Only `propose_plan` writes it (`Plan.whole_sums`),
    and the model is shown the plan without it (`authored`).

    The aggregate keeps apart every party the whole leaves open beside that
    side, the `across` words of its part on its other sides (`whole_read`),
    one total per party there, as each donor's total over every recipient.
    They are read off the part as the plan states it (`HistorySplit.kept_open`),
    so a part the translator rewrites keeps its sum in step.
    """

    whole_id: Identifier
    sum_id: Identifier


class AsksUnaccountedError(ValueError):
    """A plan leaves an ask the brief lists unaccounted for, or answers or declines one twice.

    `propose_plan` (`harness.agents.planner.tools.propose`) answers it with a typed problem naming
    the asks, so the model adds the missing `answered` or `declined` entry
    rather than reshaping requirements.
    """

    def __init__(
        self, *, asks: Sequence[str], uncovered: Sequence[int], repeated: Sequence[int]
    ) -> None:
        self.uncovered = tuple(uncovered)
        self.repeated = tuple(repeated)
        parts = []
        if self.uncovered:
            parts.append(f"neither answered nor declined: {_named_asks(asks, self.uncovered)}")
        if self.repeated:
            parts.append(f"accounted for more than once: {_named_asks(asks, self.repeated)}")
        super().__init__(
            "every ask the brief lists is answered by one `answered` entry, declined by one "
            "`declined` entry naming it in `ask_ref`, or both when the plan computes part of "
            f"it and the decline names the part it does not; {'; '.join(parts)}"
        )


def _named_asks(asks: Sequence[str], numbers: Iterable[int]) -> str:
    return ", ".join(f"ask {number} ({asks[number]!r})" for number in numbers)


class DecisionsUncitedError(ValueError):
    """A plan stating requirements makes decisions none of them cites.

    `slots` are those decisions' slots, sorted (`check_references`).
    """

    def __init__(self, slots: Iterable[str]) -> None:
        self.slots = tuple(sorted(slots))
        super().__init__(f"no evidence requirement cites the decisions {list(self.slots)!r}")


class WholeIsItsMemberError(ValueError):
    """A share or quotient answering an ask that totals across a party divides by its own members of that party.

    `requirement_id` is the share or quotient, `ask` the ask it answers,
    `party` the party the ask, the share's `over` or its pooled `axis` totals
    across, `denominator_id` the dataset
    requirement its denominator reads, and `named` the entities that
    requirement names alone on that side, each of which the numerator names
    too (`check_wholes_span_their_totals`). `propose_plan`
    (`harness.agents.planner.tools.propose`) answers it with a typed problem naming the ways
    out.
    """

    def __init__(
        self,
        *,
        requirement_id: str,
        ask: int,
        ask_text: str,
        party: str,
        denominator_id: str,
        named: Collection[str],
    ) -> None:
        self.requirement_id = requirement_id
        self.ask = ask
        self.party = party
        self.denominator_id = denominator_id
        self.named = tuple(sorted(named))
        super().__init__(
            f"{requirement_id!r} answers ask {ask} ({ask_text!r}), which totals across "
            f"{party}, but its denominator ({denominator_id!r}) names {list(self.named)!r} "
            f"alone as {party}, each of which its numerator names too, so it divides the "
            "member by itself"
        )


class ShareWholeUnstatedError(ValueError):
    """A share or quotient answering an ask that totals across no party leaves unstated what its whole totals across.

    `requirement_id` is the share or quotient and `ask` the ask it answers
    (`harness.plan.model.plan.check_shares_state_their_whole`, which
    admission runs). `propose_plan` (`harness.agents.planner.tools.propose`)
    answers it with a typed problem naming the field to state.
    """

    def __init__(self, *, requirement_id: str, ask: int, ask_text: str) -> None:
        self.requirement_id = requirement_id
        self.ask = ask
        super().__init__(
            f"{requirement_id!r} answers ask {ask} ({ask_text!r}), which totals across no "
            "party, and its `over` does not state the parties its denominator totals across"
        )


class LostSide(NamedTuple):
    """The requirement under an answer that loses parties its inputs keep, and those parties."""

    requirement_id: str
    by: tuple[str, ...]


class AskRoleDroppedError(ValueError):
    """A plan answers an ask without keeping a party the ask breaks its answer down by.

    `dropped` holds each such ask's dropped parties (`roles_not_kept`) and
    `together` every party of each of those asks that breaks down by both
    parties of a flow, which one output keeps at once, each in the word its
    `AskBreakdown.by` holds. `lost_at` names, for each ask whose answer rests on
    a step that keeps such a party, the requirement that loses it and
    which it loses; an ask it
    leaves out rests on none that does. `propose_plan` (`harness.agents.planner.tools.propose`) answers
    it with a typed problem naming each ask and party, so the model keeps
    the party or declines that part.
    """

    def __init__(
        self,
        *,
        asks: Sequence[str],
        dropped: Mapping[int, Sequence[str]],
        together: Mapping[int, Sequence[str]] | None = None,
        lost_at: Mapping[int, LostSide] | None = None,
    ) -> None:
        self.dropped = {number: tuple(roles) for number, roles in dropped.items()}
        self.together = {number: tuple(roles) for number, roles in (together or {}).items()}
        self.lost_at = dict(lost_at or {})
        named = "; ".join(
            f"ask {number} ({asks[number]!r}) by {', '.join(roles)}"
            + (
                f", which no one output keeps with the rest of {', '.join(self.together[number])}"
                if number in self.together
                else ""
            )
            for number, roles in self.dropped.items()
        )
        super().__init__(
            "the requirements answering an ask keep each party it breaks down by, open in "
            f"`across` or named in `entities`, and these drop one: {named}"
        )


class AnswerMode(TitlelessEnum):
    """What kind of answer a plan's requirements have to add up to.

    `series` answers a question that asks to see a level or a trend: a lone
    dataset requirement, unread by anything else, is itself the answer, its
    frame carrying one series per entity for a chart to draw. `computed`
    answers a question that asks for a figure the series does not state on
    its own -- a difference, growth, share, quotient, rank or total -- so every dataset
    requirement has to feed a calculation; one left unread would leave the
    plan without the figure the question asked for. Either way, `answered`
    may name a dataset requirement a calculation reads.
    """

    SERIES = "series"
    COMPUTED = "computed"


def sum_origins(sums: Iterable[WholeSum]) -> dict[str, str]:
    """Each aggregate's id in `sums` mapped to its whole's, the requirement outward text
    names in its place (`authored_text`)."""
    return {entry.sum_id: entry.whole_id for entry in sums}
