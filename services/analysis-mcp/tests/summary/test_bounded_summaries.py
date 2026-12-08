"""Every verb's digest, `digest_cells` and `verb_result()` over summaries whose lists
pass `LIST_CAP`.

`fixtures/bounded_summaries.json` holds full summaries, each a call's summary as a
dfo-apis that stated summaries whole computed it (`runner_record/bounded_summaries.py`
names the cases and records them). The paired cases are full summaries of paired
`compare` and `sum_of` calls over `paired_frames`' frames, from the engine
analysis-mcp pins (`paired_frames.paired_bodies`, `paired_frames.donor_bodies`): 40
members over 12 years, 30 members with 7 of each side left without a partner, and
two donors of one frame paired by recipient.

A full summary, bounded on analysis-mcp's side by spec-kit's shared rule
(`bound_summary`), renders as the bounded summary the pinned engine states for the
same request, and reads alike through JSON.
"""

from __future__ import annotations

import copy
import functools
import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from analysis_mcp.digest.header import digest_cells, render_summary_digest
from analysis_mcp.digest.rank import render_rank_digest
from analysis_mcp.runner.client import _unread_summary
from analysis_mcp.summary.checks import VerbSummary, result_facts
from analysis_mcp.summary.models import AggregateFacts, Bounded, EntityRank, RankFacts, ShareOfFacts
from dfo_client_contract.analysis_summary import (
    BOUNDED_MEMBER,
    CAP_STAMPS,
    FULL_MEMBER,
    LIST_CAP,
    bound_summary,
)
from pydantic import ValidationError

from ..runner_record.bounded_summaries import CASES, call
from ..support.digest_facts import facts
from ..support.engine_summaries import served_summary
from ..support.paired_frames import MANY, WIDE, donor_bodies, paired_bodies
from ..support.runner_replay import REPLIES_PATH

SUMMARIES_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "bounded_summaries.json"

_RECORDED_FULL: dict[str, Any] = {
    name: summary
    for name, summary in json.loads(SUMMARIES_PATH.read_text()).items()
    if name != "recorded_with"
}

# The paired cases by name, each the full and the bounded summary of one engine call:
# aid paired by recipient with GDP (`paired_bodies`), no cell pairing one StatVar with
# itself, and two donors of one frame paired by recipient (`donor_bodies`), every cell
# pairing one StatVar with itself.
_PAIRED_CASES: dict[str, Callable[[], tuple[dict[str, Any], dict[str, Any]]]] = {
    "paired_compare_wide": lambda: paired_bodies("compare", WIDE),
    "paired_sum_of_unmatched": lambda: paired_bodies("sum_of", MANY),
    "paired_compare_donors": lambda: donor_bodies("compare"),
    "paired_sum_of_donors": lambda: donor_bodies("sum_of"),
}


@functools.cache
def _paired_bodies(name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    return _PAIRED_CASES[name]()


class _Summaries(Mapping[str, Any]):
    """Every case's full summary by name: the recorded ones, and the paired ones,
    computed when a test first reads them."""

    def __getitem__(self, name: str) -> Any:
        if name in _PAIRED_CASES:
            return _paired_bodies(name)[0]
        return _RECORDED_FULL[name]

    def __iter__(self) -> Iterator[str]:
        return iter([*_RECORDED_FULL, *_PAIRED_CASES])

    def __len__(self) -> int:
        return len(_RECORDED_FULL) + len(_PAIRED_CASES)


_SUMMARIES = _Summaries()


# Every summary dfo-apis' runner answered the recorded tool calls with.
_RECORDED: dict[str, Any] = {
    key: reply["body"]["summary"]
    for key, reply in json.loads(REPLIES_PATH.read_text()).items()
    if isinstance(reply.get("body"), dict) and isinstance(reply["body"].get("summary"), dict)
}


def _rendered(summary: dict[str, Any]) -> dict[str, Any]:
    parsed = VerbSummary.parse(summary)
    text, cells = digest_cells(parsed)
    assert render_summary_digest(parsed) == text
    return {
        "digest": text,
        "cells": [list(cell) for cell in cells],
        "verb_result": parsed.verb_result().model_dump(mode="json"),
    }


# The header members the pinned engine states otherwise than the dfo-apis that recorded
# `bounded_summaries.json`: the call's identity, which names the engine's version, and
# the move facts it added.
_IDENTITY = frozenset({"content_version", "execution_identity", "move_facts"})

# The whole facts that dfo-apis did not state yet, as the pinned engine states them for
# each case's frames: both sides of `compare` and of `sum_of` report one reporter's
# series, of one StatVar on both sides of `compare` and of two StatVars in `sum_of`.
_PREDATED: Mapping[str, Mapping[str, object]] = {
    "compare": {"same_stat_var_cell_count": 30},
    "sum_of": {
        "same_stat_var_cell_count": 0,
        "left_entities": {"reporter": "dcid:R00"},
        "right_entities": {"reporter": "dcid:R00"},
    },
}


def _request_bodies(name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The full summary of the case `name` and the bounded summary the pinned engine
    states for the same request. A recorded full summary is stated under the pinned
    engine's header, with the facts its dfo-apis predates (`_PREDATED`), each as the
    engine states it; every other header member must be the engine's."""
    if name in _PAIRED_CASES:
        return _paired_bodies(name)
    verb, case = CASES[name]
    produced = served_summary(call(verb, *case()))
    recorded = _RECORDED_FULL[name]
    header = {
        member: value
        for member, value in produced.items()
        if member != BOUNDED_MEMBER and member not in CAP_STAMPS
    }
    differing = {
        member
        for member in {*header, *recorded} - {FULL_MEMBER}
        if header.get(member) != recorded.get(member)
    }
    assert differing <= _IDENTITY, differing
    predated = _PREDATED.get(name, {})
    assert {fact: produced[BOUNDED_MEMBER][fact] for fact in predated} == predated
    full = {**header, FULL_MEMBER: {**recorded[FULL_MEMBER], **predated}}
    return full, produced


def test_every_recorded_case_is_a_case_the_engine_runs() -> None:
    assert set(_RECORDED_FULL) == set(CASES)


@pytest.mark.parametrize("name", sorted(_SUMMARIES))
def test_a_full_summary_renders_as_the_bounded_summary_of_its_request(name: str) -> None:
    """The full summary, bounded on analysis-mcp's side, reads into the facts the
    engine's bounded summary of the same request reads into, and renders alike."""
    full, produced = _request_bodies(name)
    assert {stamp: produced[stamp] for stamp in CAP_STAMPS} == CAP_STAMPS
    assert VerbSummary.parse(full) == VerbSummary.parse(produced)
    assert _rendered(full) == _rendered(produced)


@pytest.mark.parametrize("name", sorted(_SUMMARIES))
def test_a_bounded_summary_reads_alike_through_json(name: str) -> None:
    bounded = bound_summary(_SUMMARIES[name])
    sent = json.loads(json.dumps(bounded))
    assert VerbSummary.parse(sent) == VerbSummary.parse(_SUMMARIES[name])


def _without(summary: dict[str, Any], name: str) -> dict[str, Any]:
    return {**summary, "result": {k: v for k, v in summary["result"].items() if k != name}}


def _refused(summary: Mapping[str, Any]) -> None:
    with pytest.raises(ValidationError):
        VerbSummary.parse(summary)


@pytest.mark.parametrize(
    ("name", "listed"),
    [
        ("aggregate_by_reporter", "group_summaries"),
        ("growth", "entity_growths"),
        ("compare", "period_comparisons"),
        ("sum_of", "period_sums"),
        ("share_of_keyed", "period_shares"),
        ("quotient_of_keyed", "period_quotients"),
        ("join", "matched_keys"),
        ("filter", "kept_row_summaries"),
        ("rank", "entity_ranks"),
    ],
)
def test_a_summary_missing_a_required_list_is_refused(name: str, listed: str) -> None:
    _refused(_without(_SUMMARIES[name], listed))


@pytest.mark.parametrize(
    ("name", "listed", "entry"),
    [
        ("aggregate_by_reporter", "group_summaries", None),
        ("join", "matched_keys", 3),
        ("rank_partitioned_many", "entity_ranks", "a rank"),
        ("share_of_keyed", "unmatched_keys", None),
    ],
)
def test_a_summary_with_an_entry_of_no_fields_is_refused(
    name: str, listed: str, entry: object
) -> None:
    summary = copy.deepcopy(_SUMMARIES[name])
    summary["result"][listed][0] = entry
    _refused(summary)


@pytest.mark.parametrize("name", ["share_of_unkeyed", "quotient_of_unkeyed"])
def test_an_unkeyed_entry_may_leave_out_its_key(name: str) -> None:
    summary = copy.deepcopy(_SUMMARIES[name])
    listed = "period_shares" if name.startswith("share_of") else "period_quotients"
    for entry in summary["result"][listed]:
        del entry["key"]
    rendered = _rendered(_SUMMARIES[name])
    assert _rendered(summary) == rendered
    assert _rendered(bound_summary(summary)) == rendered


def _stamped(name: str, **result: object) -> dict[str, Any]:
    """`name`'s bounded summary with `result`'s fields set, `None` removing one."""
    summary = copy.deepcopy(bound_summary(_SUMMARIES[name]))
    for field, value in result.items():
        if value is None:
            del summary["bounded"][field]
        else:
            summary["bounded"][field] = value
    return summary


@pytest.mark.parametrize(
    ("name", "result"),
    [
        ("aggregate_by_reporter", {"group_summary_count": None}),
        ("aggregate_by_reporter", {"group_summary_count": 3}),
        ("sum_of", {"left_out_count": None}),
        ("share_of_keyed", {"key_count": None}),
        ("share_of_keyed", {"unmatched_key_count": 2}),
        ("share_of_unkeyed", {"first_share": None}),
        ("quotient_of_keyed", {"zero_denominator_cell_count": None}),
        ("quotient_of_keyed", {"zero_denominator_period_count": None}),
        ("rank_limit", {"rank_blocks": None}),
        ("rank_limit", {"kept_rank_count": None}),
        ("rank", {"rank_blocks": []}),
        ("rank_per_period", {"entity_rank_count": None}),
        ("paired_compare_wide", {"cell_count": None}),
        ("paired_compare_wide", {"cell_count": LIST_CAP}),
        ("paired_sum_of_unmatched", {"member_count": 3}),
        ("paired_sum_of_unmatched", {"left_unmatched_key_count": 2}),
        ("paired_sum_of_unmatched", {"right_unmatched_key_count": None}),
        ("filter", {"kept_rows": 3}),
    ],
)
def test_a_stamped_summary_missing_or_understating_a_count_is_refused(
    name: str, result: dict[str, object]
) -> None:
    _refused(_stamped(name, **result))


def test_a_bounded_summary_holding_the_full_result_is_refused() -> None:
    full = _SUMMARIES["aggregate_by_reporter"]
    header = {name: value for name, value in full.items() if name != "result"}
    _refused({**header, "bounded": full["result"], **CAP_STAMPS})


@pytest.mark.parametrize(
    "stamps",
    [
        {"list_cap": 10},
        {"named_cap": 6},
        {"period_cap": 101},
        {"list_cap": None},
        {"period_cap": "100"},
    ],
    ids=[
        "a smaller cap",
        "a larger named cap",
        "a larger period cap",
        "no list_cap",
        "a cap of text",
    ],
)
def test_a_summary_stamped_with_another_cap_or_none_is_refused(
    stamps: dict[str, object],
) -> None:
    bounded = bound_summary(_SUMMARIES["filter"])
    _refused({name: value for name, value in (bounded | stamps).items() if value is not None})


def test_rank_blocks_must_fit_the_calls_partitions() -> None:
    partitioned = _stamped("rank_partitioned_many")
    for block in partitioned["bounded"]["rank_blocks"]:
        block.update(partitions=[], omitted_partitions=[], omitted_partition_count=0)
    _refused(partitioned)
    plain = _stamped("rank")
    plain["bounded"]["rank_blocks"][0]["partitions"] = [
        {"key": [["reporter", "dcid:R00"]], "count": 1}
    ]
    _refused(plain)
    # 40 shown partitions, 20 of them showing no rank: past the partition cap.
    widened = _stamped("rank_partitioned_many")
    (block,) = widened["bounded"]["rank_blocks"]
    named = block["omitted_partitions"]
    unnamed = block["omitted_partition_count"] - len(named)
    block["partitions"] = [*block["partitions"], *named]
    block["omitted_partitions"] = [
        {"key": [["destination", f"dcid:D{index:02d}"]], "count": 3}
        for index in range(block["partition_count"] - unnamed, block["partition_count"])
    ]
    block["omitted_partition_count"] = unnamed
    _refused(widened)


def test_a_partition_cut_breach_surfaces_its_code() -> None:
    """The refusal carries spec-kit's code in its context, and the reason the runner
    client states names it."""
    widened = _stamped("rank_partitioned_many")
    (block,) = widened["bounded"]["rank_blocks"]
    named = block["omitted_partitions"]
    unnamed = block["omitted_partition_count"] - len(named)
    block["partitions"] = [*block["partitions"], *named]
    block["omitted_partitions"] = []
    block["omitted_partition_count"] = unnamed
    with pytest.raises(ValidationError) as caught:
        VerbSummary.parse(widened)

    (error,) = caught.value.errors()
    assert error["ctx"]["code"] == "partition_cut_invalid"
    assert "partition_cut_invalid" in _unread_summary(caught.value)


# Of each list a reduction cuts, a field no cut reads.
_UNREAD = {
    "aggregate_by_reporter": ("group_summaries", "row_count"),
    "growth": ("entity_growths", "value_start"),
    "compare": ("period_comparisons", "left_value"),
    "sum_of": ("period_sums", "left_value"),
    "share_of_keyed": ("period_shares", "numerator_value"),
    "quotient_of_keyed": ("period_quotients", "numerator_value"),
    "join": ("matched_keys", "time_period"),
    "filter": ("kept_row_summaries", "row_key"),
    "rank_limit": ("entity_ranks", "value"),
    "rank_partitioned_many": ("entity_ranks", "value"),
    "paired_compare_wide": ("cells", "left_value"),
}


@pytest.mark.parametrize("name", sorted(_UNREAD))
def test_a_full_summary_reads_no_entry_its_digest_leaves_out(name: str) -> None:
    """Every entry the bound drops, and no series point restates, holds a malformed
    field the cut does not read, and the summary renders as it did: a dropped entry is
    never read into a model. A series point is an entry of the list as the list states
    it (`series_points`), so the model reads it whether the cut keeps it or not."""
    summary = copy.deepcopy(_SUMMARIES[name])
    listed, unread = _UNREAD[name]
    bounded = bound_summary(summary)["bounded"]
    stated = [
        point[entry]
        for point in bounded.get("series_points", ())
        for entry in ("first", "latest", "lowest", "highest")
    ]
    kept = {json.dumps(entry) for entry in [*bounded[listed], *stated]}
    dropped = [entry for entry in summary["result"][listed] if json.dumps(entry) not in kept]
    assert dropped
    for entry in dropped:
        entry[unread] = {"not": "a value"}

    assert _rendered(summary) == _rendered(_SUMMARIES[name])


@pytest.mark.parametrize(
    ("name", "listed", "field"),
    [
        ("join", "matched_keys", "left_value"),
        ("aggregate_by_reporter", "group_summaries", "value"),
        ("rank_limit", "entity_ranks", "rank"),
        ("share_of_keyed", "period_shares", "key"),
    ],
)
def test_a_full_summary_with_a_malformed_field_a_cut_reads_is_refused(
    name: str, listed: str, field: str
) -> None:
    """The refusal places the field at its loc and states the rule's message once,
    with no loc written into it."""
    summary = copy.deepcopy(_SUMMARIES[name])
    summary["result"][listed][-1][field] = True
    with pytest.raises(ValidationError) as caught:
        VerbSummary.parse(summary)

    (error,) = caught.value.errors()
    assert error["loc"][:2] == ("result", listed)
    assert "/".join(map(str, error["loc"])) not in error["msg"]


@pytest.mark.parametrize(
    ("name", "stated"),
    [
        ("aggregate_by_reporter", {"group_summary_count": 32}),
        ("join", {"matched_key_count": 7}),
        ("share_of_keyed", {"key_count": 3}),
        ("quotient_of_keyed", {"zero_denominator_periods": []}),
        ("rank", {"rank_blocks": []}),
        ("paired_compare_wide", {"member_count": 40}),
    ],
)
def test_a_full_summary_stating_a_count_is_refused(name: str, stated: dict[str, object]) -> None:
    """A summary with no stamp is the full result, which states no count: one that
    does is refused, its count neither trusted nor replaced."""
    summary = copy.deepcopy(_SUMMARIES[name])
    summary["result"] |= stated
    _refused(summary)


def _short(listed: str) -> Callable[[dict[str, Any]], None]:
    def cut(result: dict[str, Any]) -> None:
        result[listed] = result[listed][:-1]

    return cut


def _block_without(field: str) -> Callable[[dict[str, Any]], None]:
    def cut(result: dict[str, Any]) -> None:
        for block in result["rank_blocks"]:
            del block[field]

    return cut


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("aggregate_by_reporter", _short("group_summaries")),
        ("sum_of", _short("left_out")),
        ("share_of_keyed", _short("unmatched_keys")),
        ("share_of_unkeyed", _short("period_shares")),
        ("quotient_of_keyed", _short("zero_denominator_periods")),
        ("rank_limit", _short("entity_ranks")),
        ("rank_partitioned_many", _short("entity_ranks")),
        ("rank_partitioned_many", _block_without("partition_count")),
        ("rank_per_period", _block_without("time_period")),
    ],
    ids=[
        "aggregate",
        "sum_of left_out",
        "share_of unmatched",
        "share_of un-keyed",
        "quotient_of zero periods",
        "rank",
        "rank partitioned",
        "rank partition_count",
        "rank per period time_period",
    ],
)
def test_a_stamped_summary_holding_fewer_entries_than_it_shows_is_refused(
    name: str, change: Callable[[dict[str, Any]], None]
) -> None:
    """A stamped list holds `min(count, cap)` entries, a partitioned rank block states
    its `partition_count`, and a per-period block its `time_period`."""
    summary = _stamped(name)
    change(summary["bounded"])
    _refused(summary)


def test_a_facts_model_holds_only_the_bounded_shape() -> None:
    """A model built from a full result is refused, with its counts stated or not; read
    from the summary, it is the model a parse gives."""
    full = _SUMMARIES["aggregate_by_reporter"]["result"]
    with pytest.raises(ValidationError):
        AggregateFacts(**full)
    with pytest.raises(ValidationError):
        AggregateFacts(**full, group_summary_count=len(full["group_summaries"]))

    summary = _SUMMARIES["aggregate_by_reporter"]
    assert result_facts(summary) == VerbSummary.parse(bound_summary(summary)).result


def test_a_bounded_list_offers_no_membership_test() -> None:
    """A list the bound may cut is read whole only through `shown` and `count`: it
    refuses `in` and iteration, so no reader takes a set difference over a cut list."""
    result = VerbSummary.parse(_SUMMARIES["share_of_keyed"]).result
    assert isinstance(result, ShareOfFacts)
    periods = result.numerator_periods
    assert isinstance(periods, Bounded)
    with pytest.raises(TypeError):
        periods.shown[0] in periods  # noqa: B015  # the test is that `in` raises
    with pytest.raises(TypeError):
        iter(periods)


def test_the_periods_one_side_alone_reports_are_read_as_the_summary_states_them() -> None:
    """The periods-left-out line counts `numerator_unmatched_periods` as stated, whatever
    the period lists beside it hold."""
    summary = _stamped(
        "share_of_keyed",
        numerator_unmatched_periods=["1990", "1991", "1992", "1993", "1994"],
        numerator_unmatched_period_count=9,
    )
    assert "1990" not in summary["bounded"]["numerator_periods"]
    digest = render_summary_digest(VerbSummary.parse(summary))
    assert "Only the part has data for 9 years, so no figure is given there." in digest


@pytest.mark.parametrize("entries", [5, 30], ids=["under the cap", "over the cap"])
@pytest.mark.parametrize(
    ("growth_rate", "read"), [(2, True), (True, False), ("1.5", False)], ids=["int", "bool", "str"]
)
def test_a_value_a_cut_reads_refuses_alike_at_any_length(
    entries: int, growth_rate: object, read: bool
) -> None:
    """A read leaf is a JSON number, read strictly whether the cut reads it (a list
    longer than `LIST_CAP`) or only the model does."""
    summary = copy.deepcopy(_SUMMARIES["growth"])
    summary["result"]["entity_growths"] = summary["result"]["entity_growths"][:entries]
    summary["result"]["entity_growths"][0]["growth_rate"] = growth_rate
    if read:
        assert VerbSummary.parse(summary).result.entity_growths.count == entries
    else:
        _refused(summary)


def _misplaced_partition(result: dict[str, Any]) -> None:
    result["rank_blocks"][0]["partitions"][0]["key"] = [["destination", "dcid:Elsewhere"]]


def _undercounted_partition(result: dict[str, Any]) -> None:
    for block in result["rank_blocks"]:
        for partition in block["partitions"]:
            partition["count"] = 0


def _rank_past_the_limit(result: dict[str, Any]) -> None:
    result["entity_ranks"][0]["rank"] = result["limit"] + 1


def _reordered_partitions(result: dict[str, Any]) -> None:
    """The partitions listed last first, so the preview's extra row would go to
    another partition than the one showing it."""
    result["rank_blocks"][0]["partitions"].reverse()


def _no_zero_denominator_period(result: dict[str, Any]) -> None:
    result |= {"zero_denominator_periods": [], "zero_denominator_period_count": 0}


def _unsorted_zero_denominator_periods(result: dict[str, Any]) -> None:
    result["zero_denominator_periods"].reverse()


def _empty_one_sided_periods(result: dict[str, Any]) -> None:
    result["numerator_only_periods"][0]["period_count"] = 0


def _one_sided_periods_backwards(result: dict[str, Any]) -> None:
    pair = result["numerator_only_periods"][0]
    pair |= {"period_count": 2, "first": "2099", "last": "1800"}


def _share_dropped_from_its_key(result: dict[str, Any]) -> None:
    result["period_shares"] = result["period_shares"][1:]


def _key_share_count_raised(result: dict[str, Any]) -> None:
    result["key_share_counts"][0]["count"] += 1


def _partition_counts_short_of_the_block(result: dict[str, Any]) -> None:
    result["rank_blocks"][0]["partitions"][0]["count"] -= 1


def _first_share_after_the_shown(result: dict[str, Any]) -> None:
    result["first_share"] = result["latest_share"]


def _first_share_of_no_shares(result: dict[str, Any]) -> None:
    result |= {"period_shares": [], "period_share_count": 0, "key_count": 0}
    result["latest_share"] = None


def _first_share_of_an_unmatched_period(result: dict[str, Any]) -> None:
    result["first_share"] = {**result["first_share"], "time_period": "1800"}


def _keyed_first_share(result: dict[str, Any]) -> None:
    result["first_share"] = result["period_shares"][0]


def _raised(count: str) -> Callable[[dict[str, Any]], None]:
    def raise_count(result: dict[str, Any]) -> None:
        result[count] += 1

    return raise_count


def _more_cells_than_members_over_periods(result: dict[str, Any]) -> None:
    result["cell_count"] = result["member_count"] * result["intersected_periods_count"] + 1


def _same_stat_var_cells_past(cells: str) -> Callable[[dict[str, Any]], None]:
    def overcount(result: dict[str, Any]) -> None:
        result["same_stat_var_cell_count"] = result[cells] + 1

    return overcount


def _every_cell_matching_across_unequal_sides(cells: str) -> Callable[[dict[str, Any]], None]:
    """Every cell pairs one StatVar with itself, and the left side measures a StatVar
    more than the right."""

    def mismatch(result: dict[str, Any]) -> None:
        result["same_stat_var_cell_count"] = result[cells]
        result["left_stat_vars"] = [*result["left_stat_vars"], "dcid:Other"]
        result["left_stat_vars_count"] += 1

    return mismatch


def _swapped_head(result: dict[str, Any]) -> None:
    """The head swapped with the first rank after it of another number."""
    ranks = result["entity_ranks"]
    later = next(i for i, rank in enumerate(ranks) if rank["rank"] != ranks[0]["rank"])
    ranks[0], ranks[later] = ranks[later], ranks[0]


def _head_past_rank_one(result: dict[str, Any]) -> None:
    for rank in result["entity_ranks"]:
        rank["rank"] += 1


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("rank_partitioned_many", _misplaced_partition),
        ("rank_partitioned_deep", _undercounted_partition),
        ("rank_limit", _rank_past_the_limit),
        ("rank_partitioned_deep", _reordered_partitions),
        ("quotient_of_keyed", _no_zero_denominator_period),
        ("quotient_of_keyed", _unsorted_zero_denominator_periods),
        ("share_of_keyed", _empty_one_sided_periods),
        ("share_of_keyed", _one_sided_periods_backwards),
        ("share_of_keyed", _share_dropped_from_its_key),
        ("share_of_keyed", _key_share_count_raised),
        ("rank_partitioned_deep", _partition_counts_short_of_the_block),
        ("share_of_unkeyed", _first_share_after_the_shown),
        ("share_of_unkeyed", _first_share_of_no_shares),
        ("share_of_unkeyed", _first_share_of_an_unmatched_period),
        ("share_of_keyed", _keyed_first_share),
        ("share_of_unkeyed", _raised("period_share_count")),
        ("compare", _raised("period_comparison_count")),
        ("sum_of", _raised("period_sum_count")),
        ("sum_of", _raised("left_out_count")),
        ("rank", _raised("entity_rank_count")),
        ("paired_compare_wide", _more_cells_than_members_over_periods),
        ("compare", _same_stat_var_cells_past("period_comparison_count")),
        ("sum_of", _same_stat_var_cells_past("period_sum_count")),
        ("paired_compare_wide", _same_stat_var_cells_past("cell_count")),
        ("compare", _every_cell_matching_across_unequal_sides("period_comparison_count")),
        ("sum_of", _every_cell_matching_across_unequal_sides("period_sum_count")),
        ("paired_compare_wide", _every_cell_matching_across_unequal_sides("cell_count")),
        ("rank", _swapped_head),
        ("rank_partitioned_deep", _swapped_head),
        ("rank", _head_past_rank_one),
        ("rank_per_period", _head_past_rank_one),
    ],
    ids=[
        "rank outside its partitions",
        "partition counts fewer",
        "rank past the limit",
        "partition shows other than its preview",
        "zero-denominator cells in no period",
        "zero-denominator periods unsorted",
        "one-sided pair of no periods",
        "one-sided pair whose last period is before its first",
        "shown key missing a share",
        "key share count past its shares",
        "partition counts short of the block",
        "first share after the shown",
        "first share of no shares",
        "first share of a period not matched",
        "keyed share_of stating a first share",
        "share count past the matched periods",
        "comparison count past the intersected periods",
        "sum count past the intersected periods",
        "left-out count past the periods one side reports",
        "ranked count past the kept ranks of an unlimited ranking",
        "cells past members times periods",
        "same-StatVar cells past the compared periods",
        "same-StatVar cells past the summed periods",
        "same-StatVar cells past the paired cells",
        "compared periods all matching across sides of unequal StatVar counts",
        "summed periods all matching across sides of unequal StatVar counts",
        "paired cells all matching across sides of unequal StatVar counts",
        "ranks out of order",
        "partition's ranks out of order",
        "head past rank 1",
        "period's head past rank 1",
    ],
)
def test_a_stamped_result_its_digest_would_misstate_is_refused(
    name: str, change: Callable[[dict[str, Any]], None]
) -> None:
    summary = _stamped(name)
    change(summary["bounded"])
    _refused(summary)


@pytest.mark.parametrize(
    ("name", "stated"),
    [("rank_limit", {"rows": 24}), ("rank_limit", {"ranked_before_limit": 33})],
    ids=["rows past kept ranks", "ranked_before_limit past ranked entries"],
)
def test_a_rank_summary_whose_rows_or_ranked_before_limit_misstate_its_result_is_refused(
    name: str, stated: dict[str, int]
) -> None:
    _refused({**_stamped(name), **stated})


def test_dfo_apis_states_rank_numbers_limits_and_per_period_as_json_integers_and_booleans() -> None:
    """The strict `ReadInteger` and boolean leaves of a rank result fit what dfo-apis'
    engine states: every recorded rank summary's `rank` and `limit` are JSON integers
    and its `per_period` a JSON boolean."""
    ranks = [
        summary.get(FULL_MEMBER) or summary[BOUNDED_MEMBER]
        for summary in (*_SUMMARIES.values(), *_RECORDED.values())
        if summary["verb"] == "rank"
    ]
    assert len(ranks) > 10
    assert {type(result["per_period"]) for result in ranks} == {bool}
    assert {type(result["limit"]) for result in ranks} <= {int, type(None)}
    assert int in {type(result["limit"]) for result in ranks}
    assert {type(rank["rank"]) for result in ranks for rank in result["entity_ranks"]} == {int}


class _CountedRanks(tuple):
    """A tuple of ranks that counts the passes made over it."""

    passes = 0

    def __iter__(self) -> Iterator[Any]:
        type(self).passes += 1
        return super().__iter__()


def _passes_over_ranks(periods: int, *, partition_by: tuple[str, ...]) -> int:
    """The passes made over the shown ranks of a ranking of 3 entities in each of
    `periods` periods, by its facts model's checks and its digest. Ranked within
    `destination`, each entity is a partition of its own."""
    partitioned = bool(partition_by)
    ranks = tuple(
        EntityRank(
            entity_key=(("destination", f"dcid:D{entity}"), ("reporter", f"dcid:R{entity}"))
            if partitioned
            else (("reporter", f"dcid:R{entity}"),),
            value=float(10 - entity),
            rank=1 if partitioned else entity + 1,
            row_count=1,
            coverage_fraction=1.0,
            time_period=str(1000 + period),
        )
        for period in range(periods)
        for entity in range(3)
    )
    bounded = facts(
        RankFacts,
        partition_by=partition_by,
        periods_in_window=(),
        overall_coverage_fraction=1.0,
        entity_ranks=ranks,
        per_period=True,
    )
    ranks = bounded.entity_ranks
    counted = RankFacts.model_construct(
        **(
            dict(bounded)
            | {
                "entity_ranks": Bounded(
                    shown=_CountedRanks(ranks.shown), count=ranks.count, cap=ranks.cap
                )
            }
        )
    )
    _CountedRanks.passes = 0
    counted._bounded(SimpleNamespace(context={"partition_by": partition_by}))  # its validator
    render_rank_digest(
        rank_by=("reporter",),
        partition_by=partition_by,
        result=counted,
    )
    return _CountedRanks.passes


@pytest.mark.parametrize("partition_by", [(), ("destination",)], ids=["overall", "partitioned"])
def test_a_ranking_per_period_is_checked_and_rendered_in_passes_that_do_not_grow(
    partition_by: tuple[str, ...],
) -> None:
    """The ranks are grouped by period once for the checks and once for the digest
    (`summary.ranks_by_block`), so 40 periods take as many passes over them as 4."""
    many = _passes_over_ranks(40, partition_by=partition_by)
    assert many == _passes_over_ranks(4, partition_by=partition_by)
