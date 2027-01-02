"""Why dfo-apis refuses a calculation, in the words of the tool that was called.

A `/v2` problem's `detail` is written for a caller of the API: it names the steps, inputs and
members of a posted definition, which the caller of a tool has never seen. `_CAUSES` words each
cause of a refused step by what it means and by the change that mends it, with the arguments a
tool takes for the parts of a change (`names`). It has two readings of a cause: `calculation`,
for a tool that computes over frames, and `total`, for a fetch that adds up a dataset's series.

A calculation is refused for more than its cause and its `params` say, such as the units of two
sides. A cause with no `reason` is told by what dfo-apis answered (`quoted`): its `detail`, fenced
and as it stands. What a name in that text stands for in the call is said after it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from common.apis.v2_problem import V2Problem
from common.mcp.refusal import fenced_detail
from common.reading.lists import joined


@dataclass(frozen=True, slots=True, kw_only=True)
class Words:
    """Why a call is refused, as sentences, and the `edit` that mends it. `at` is the part of the
    call at fault, a key of the caller's `names`, where the cause itself says which."""

    reason: str | None = None
    edit: str | None = None
    at: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class _Cause:
    calculation: Words = field(default_factory=Words)
    total: Words | None = None


# Each way past a figure that counts amounts twice answers another question.
_ASK_WHICH = "When the question does not say which it wants, ask the user."


def _no_member_shared(by: str) -> _Cause:
    """Two sides without a member in common, whose columns the arguments `by` pair."""
    return _Cause(
        calculation=Words(
            reason="No member of one side is on the other.",
            edit="Pass frames that have the same members, or pair the columns that name them with "
            f"{by}.",
        )
    )


_COMPARED_SIDES = _no_member_shared("{by}")
_DIVIDED_SIDES = _no_member_shared("{share_by}")
_OTHER_DENOMINATOR = "Pass another frame as {denominator}."
_FIXED_YEARS = "Write {start} and {end} as years of four digits, such as 2020."


def search_again(how: str) -> str:
    """The edit for data that has to be read `how`, such as "with one unit"."""
    return (
        f"Search for the data again {how}, call get_data on the dataset it finds, and pass that "
        "frame_ref."
    )


_CAUSES: Mapping[str, _Cause] = {
    "breakdown_label_ambiguous": _Cause(
        calculation=Words(
            reason="A name the call keeps rows by stands for more than one code.",
            edit="Give the id of one code in its place.",
        )
    ),
    "compare_no_key_matched": _COMPARED_SIDES,
    "sum_of_no_key_matched": _COMPARED_SIDES,
    "quotient_of_no_key_matched": _DIVIDED_SIDES,
    "share_of_key_unmatched": _DIVIDED_SIDES,
    "composed_unit_sum_unsupported": _Cause(
        calculation=Words(
            reason="The values are of one measure per another, and rates have no sum.",
            edit="Add up each of the two measures first, then divide the sums with quotient_of, or "
            'set aggregation to "mean".',
        ),
        total=Words(reason="the figures are ratios, and ratios cannot be added up"),
    ),
    "coverage_insufficient": _Cause(
        calculation=Words(
            edit="Filter the frame to the members or years that have data, then pass that result's "
            "frame_ref."
        ),
        total=Words(
            reason="too few of the providers, recipients or places have data in every year for one "
            "total",
            edit="Name fewer of them in {places}, or a shorter {window}",
            at="scope",
        ),
    ),
    "cross_frame_facet_mismatch": _Cause(
        calculation=Words(
            reason="The two sides use different measurement methods or sources.",
            edit="Call get_data for both with the same measurementMethod or provenance in "
            "scope.facets, and pass those frames.",
        )
    ),
    "cross_frame_unit_unbound": _Cause(
        calculation=Words(
            reason="One side has a unit and the other has none, so the two cannot be combined.",
            edit="Pass frames that both have a unit.",
        )
    ),
    "cross_frame_unit_mismatch": _Cause(
        calculation=Words(
            edit="Call get_data for both sides with the same unit in scope.facets, and pass those "
            "frames."
        )
    ),
    # Its edit depends on the calculation, so the caller gives it.
    "derived_input_ordinal": _Cause(
        calculation=Words(
            reason="The frame holds rank positions, or differences of them, and no measured "
            "values. They can be subtracted, and not added, ranked, divided or read as a relative "
            "change."
        )
    ),
    "facet_heterogeneous": _Cause(
        calculation=Words(
            reason="The frame has values by more than one measurement method or source.",
            edit="Call get_data with one measurementMethod or provenance in scope.facets, and pass "
            "that frame_ref.",
        ),
        total=Words(
            reason="the figures come from more than one source or measurement method, which cannot "
            "be added up",
            edit="Name one under {source} or {method}",
            at="facets",
        ),
    ),
    "filter_unit_conversion_unsupported": _Cause(
        calculation=Words(
            reason="No filter can read a converted unit.",
            edit="Leave the predicate on unit out, and call get_data for the data in the unit to "
            "keep.",
        )
    ),
    "growth_gap_year": _Cause(
        calculation=Words(
            reason="No member has a value in both the first and the last year.",
            edit="Choose a {start} and a {end} that have data.",
        )
    ),
    "join_no_common_key_columns": _Cause(
        calculation=Words(
            reason="The two frames have no column in common to match on.",
            edit="Pass frames that share one, or pair two of their columns with join_keys and "
            "right_keys.",
        )
    ),
    "join_output_collision": _Cause(
        calculation=Words(
            reason="The two sides are the same variable in the same unit, so the joined rows could "
            "not be told apart.",
            edit="Join two different variables.",
        )
    ),
    # Each names the member, which dfo-apis alone can say.
    "left_out_member_absent": _Cause(
        calculation=Words(
            edit="Pass a frame with a row for each member left out, or drop leave_out from the call."
        )
    ),
    "left_out_group_without_members": _Cause(
        calculation=Words(edit="Name each member of the group in leave_out.")
    ),
    "left_out_member_held": _Cause(
        calculation=Words(
            edit="Filter the frame to rows that do not include one another, then pass that "
            "result's frame_ref."
        )
    ),
    "mixed_time_grain": _Cause(
        calculation=Words(
            reason="The frame has periods of different lengths, such as years and months.",
            edit="Filter its time_period to periods of one length, then pass that result's "
            "frame_ref.",
        ),
        total=Words(
            reason="the figures cover periods of different lengths, such as years and months, which "
            "cannot be added up"
        ),
    ),
    "non_finite_result": _Cause(
        calculation=Words(
            reason="The calculation gives no finite value, because it divides by zero or the "
            "figures are too large.",
            edit="Filter those rows out of the frame, then pass that result's frame_ref.",
        )
    ),
    "period_ends_before_it_starts": _Cause(
        calculation=Words(
            reason="The period does not start before it ends, counted from the latest year of the "
            "data.",
            edit="Change {start} or {end} so that the first year comes before the last, or pass a "
            "frame with more years.",
        )
    ),
    "quotient_of_side_unit_unsupported": _Cause(
        calculation=Words(
            reason="The calculation divides a value that is itself a ratio.",
            edit="Divide the figures the ratio was made from.",
        )
    ),
    "quotient_of_zero_denominator": _Cause(
        calculation=Words(
            reason="The denominator adds up to zero in every period.",
            edit=_OTHER_DENOMINATOR,
        )
    ),
    # A share is refused for one period, which dfo-apis names.
    "share_of_zero_denominator": _Cause(calculation=Words(edit=_OTHER_DENOMINATOR)),
    "role_ambiguous": _Cause(
        total=Words(
            reason="the platform cannot keep the places of this dataset apart while it adds up the "
            "series",
            edit="Name the places in {places}",
        )
    ),
    "rolling_grain_unsupported": _Cause(
        calculation=Words(
            reason="A latest year can be found for yearly data only.",
            edit=_FIXED_YEARS,
        )
    ),
    "rolling_populations_differ": _Cause(
        calculation=Words(
            reason="The parts of the calculation do not count their latest year over the same data.",
            edit=_FIXED_YEARS,
        )
    ),
    "series_counted_twice": _Cause(
        calculation=Words(
            edit="Give the series that includes the others alone, or the ones inside it without it. "
            f"To set two of them against each other, call compare. {_ASK_WHICH}"
        )
    ),
    "share_of_itself": _Cause(
        calculation=Words(
            reason="The calculation divides each amount by itself.",
            edit="Leave out {partners} to divide every line by one total, then call again. With "
            "no {parts}, name there the columns to add up, or pass as {denominator} a total of them.",
        )
    ),
    "share_part_outside": _Cause(
        calculation=Words(
            edit="Pass as {denominator} data that includes the numerator, for the same places and "
            "years, then call again. To divide one by the other as a ratio, call quotient_of."
        )
    ),
    "stat_var_unresolved": _Cause(
        total=Words(
            reason="this dataset holds several variables that the platform cannot put into one total"
        )
    ),
    "stock_added_over_years": _Cause(
        calculation=Words(
            edit='Read one year, set aggregation to "mean", or call growth for the change between '
            f"two years. {_ASK_WHICH}"
        )
    ),
    "unit_heterogeneous": _Cause(
        calculation=Words(edit=search_again("with one unit")),
        total=Words(
            reason="the figures are in more than one unit, which cannot be added up",
            edit="Name one unit under {unit}, or places that share one in {places}",
            at="unit",
        ),
    ),
}


def calculation_words(
    problem: V2Problem, *, names: Mapping[str, str], known_as: Mapping[str, str]
) -> Words:
    """What is said of `problem`, a refused calculation over frames. `names` has the tool's
    argument for each part an edit names, and `known_as` what each name of the posted definition
    is in the call, for a reason that dfo-apis alone can give."""
    words = cause_words(problem.cause, names=names)
    return replace(words, reason=words.reason or quoted(problem, known_as=known_as))


def cause_words(cause: str | None, *, names: Mapping[str, str]) -> Words:
    """What is said of a calculation refused for `cause` before dfo-apis reads it, as
    `calculation_words` says it. Empty for a cause without words of its own."""
    return _named((_CAUSES.get(cause or "") or _Cause()).calculation, names)


def total_words(cause: str | None, *, names: Mapping[str, str]) -> Words | None:
    """Why the series of one dataset have no total or breakdown, as a clause, with an edit where
    one gives a total. `None` for a cause that is no fault a fetch can mend."""
    words = (_CAUSES.get(cause or "") or _Cause()).total
    return None if words is None else _named(words, names)


def _named(words: Words, names: Mapping[str, str]) -> Words:
    return replace(words, edit=words.edit and words.edit.format_map(names))


def quoted(problem: V2Problem, *, known_as: Mapping[str, str] | None = None) -> str:
    """What dfo-apis says of `problem`, as sentences: its detail, fenced and whole, or its title
    where it has none. Each name of `known_as` that the detail has is explained after it."""
    if not problem.detail:
        return f"{(problem.title or problem.code).rstrip('.')}."
    stop = "" if problem.detail.endswith((".", "!", "?")) else "."
    text = f"{fenced_detail(problem.detail)}{stop}"
    held = set(re.findall(r"\w+", problem.detail))
    met = [f"{name} is {known}" for name, known in (known_as or {}).items() if name in held]
    return f"{text} In that text, {joined(met)}." if met else text
