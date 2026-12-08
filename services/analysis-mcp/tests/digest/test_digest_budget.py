"""The digest budget: a committed baseline, a size ceiling, and two named
size-regression checks -- scaled down from `services/data-mcp/tests/search/test_digest_budget.py`'s
own three-gate shape to what `render_aggregate_digest`'s single, undiscriminated
digest shape needs (no status/candidate-sweep machinery, since `aggregate` has
neither).

Failure messages naming `just analysis-digest-baseline` mean a deliberate
digest change, not a regression: the recipe re-measures the corpus and
rewrites `digest_baseline.json`, and the diff of that regeneration is the
review artifact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from analysis_mcp.digest import header, row_ops
from analysis_mcp.digest.header import DIGEST_MAX_CHARS, digest_cells, render_summary_digest
from analysis_mcp.digest.shared import stating_caveats
from analysis_mcp.summary.models import JoinFacts
from common.mcp.echoed_text import truncate_value
from testkit.digest_budget import assert_ids_match, regenerate_baseline_if_requested

from ..support.digest_corpus import (
    CASES,
    CEILING,
    COMPARE_CASES,
    FILTER_CASES,
    FRAME_PAIR_CASES,
    FRAME_PAIRS,
    GROWTH_CASES,
    JOIN_CASES,
    LONGEST_LABELS,
    PAIRED_CASES,
    QUOTIENT_OF_CASES,
    RANK_CASES,
    SHARE_OF_CASES,
    SUM_OF_CASES,
    VECTOR_CASES,
)

# The root conftest.py chdirs every test into a tmp_path, so this must be absolute.
_BASELINE_PATH = Path(__file__).resolve().parent.parent / "digest_baseline.json"
_REGENERATE = "just analysis-digest-baseline"

_ALL_CASES = (
    tuple(CASES)
    + tuple(FRAME_PAIR_CASES)
    + tuple(GROWTH_CASES)
    + tuple(COMPARE_CASES)
    + tuple(RANK_CASES)
    + tuple(SHARE_OF_CASES)
    + tuple(SUM_OF_CASES)
    + tuple(PAIRED_CASES)
    + tuple(QUOTIENT_OF_CASES)
    + tuple(JOIN_CASES)
    + tuple(FILTER_CASES)
    + tuple(VECTOR_CASES)
)


def _measure(case) -> dict[str, Any]:
    digest = case.render(**case.kwargs)
    return {"id": case.id, "digest_chars": len(digest)}


@pytest.fixture(scope="module")
def measurements() -> dict[str, dict[str, Any]]:
    return {case.id: _measure(case) for case in _ALL_CASES}


@pytest.fixture(scope="module", autouse=True)
def _regenerate_baseline_if_requested(measurements: dict[str, dict[str, Any]]) -> None:
    """Rewrite the committed baseline when `DIGEST_BASELINE_UPDATE=1`, following
    `data_mcp`'s own precedent for a manually-invoked write (the `just
    analysis-digest-baseline` recipe)."""
    regenerate_baseline_if_requested(_BASELINE_PATH, measurements)


@pytest.fixture(scope="module")
def baseline(_regenerate_baseline_if_requested: None) -> dict[str, Any]:
    return json.loads(_BASELINE_PATH.read_text())


@pytest.fixture(scope="module")
def baseline_by_id(baseline: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {case["id"]: case for case in baseline["cases"]}


# Gate 1: corpus and baseline ids match exactly, both ways ------------------------


def test_corpus_and_baseline_ids_match_exactly(
    measurements: dict[str, dict[str, Any]], baseline_by_id: dict[str, dict[str, Any]]
) -> None:
    assert_ids_match(measurements, baseline_by_id, regenerate=_REGENERATE)


# Gate 2: every case's digest stays under the ceiling ------------------------------


@pytest.mark.parametrize(
    "case_id", [case.id for case in _ALL_CASES], ids=[case.id for case in _ALL_CASES]
)
def test_digest_chars_stay_within_the_ceiling(
    case_id: str, measurements: dict[str, dict[str, Any]]
) -> None:
    measured = measurements[case_id]
    assert measured["digest_chars"] <= CEILING, (
        f"{case_id}: {measured['digest_chars']} chars exceeds the ceiling of {CEILING}. "
        f"Regenerate the baseline to see the current numbers ({_REGENERATE}); if the growth "
        "is deliberate, raise CEILING in digest_corpus.py, otherwise this is a size regression."
    )


@pytest.mark.parametrize(
    "case_id", [case.id for case in _ALL_CASES], ids=[case.id for case in _ALL_CASES]
)
def test_measurements_match_the_committed_baseline(
    case_id: str, measurements: dict[str, dict[str, Any]], baseline_by_id: dict[str, dict[str, Any]]
) -> None:
    measured = measurements[case_id]
    expected = baseline_by_id[case_id]
    assert measured["digest_chars"] == expected["digest_chars"], (
        f"{case_id}: digest size drifted from the committed baseline "
        f"({expected['digest_chars']} -> {measured['digest_chars']} chars). "
        f"Regenerate the baseline if this is deliberate: {_REGENERATE}"
    )


@pytest.mark.parametrize("case", VECTOR_CASES, ids=[case.id for case in VECTOR_CASES])
def test_vector_digests_with_the_longest_labels_stay_within_the_total_budget(case) -> None:
    """Each spec-kit vector's digest, every cell labelled at `MAX_LABEL_CHARS`, fits
    `DIGEST_MAX_CHARS` before the backstop: no summary the contract allows reaches it."""
    chars = len(case.render(**case.kwargs, labels=LONGEST_LABELS))
    assert chars <= DIGEST_MAX_CHARS, (case.id, chars)


@pytest.mark.parametrize("checked", ["by-digest-cells", "on-the-final-render"])
def test_a_digest_of_many_cut_labels_never_passes_the_ceiling(
    checked: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A label cut to fit its cell gains `...(truncated)`, so a digest naming 60 cells,
    each labelled past `MAX_LABEL_CHARS`, falls back to its header when the labelled
    render would pass the ceiling, whether `digest_cells` decides it or the final
    render `analysis_mcp.runner.pipeline` sends."""
    [case] = [case for case in VECTOR_CASES if case.id == "vector_filter"]
    summary = case.kwargs["summary"]
    labelled = render_summary_digest(summary, labels=LONGEST_LABELS, decided=True)
    monkeypatch.setattr(header, "DIGEST_MAX_CHARS", len(labelled) - 1)

    if checked == "by-digest-cells":
        # digest_cells itself decides on the header, naming no cell to label.
        final, cells = digest_cells(summary)
        assert cells == []
    else:
        final = render_summary_digest(summary, labels=LONGEST_LABELS, decided=True)

    assert len(final) < len(labelled)


def _stated_warnings(case) -> tuple[str, ...]:
    result = case.kwargs.get("result") or getattr(case.kwargs.get("summary"), "result", None)
    return tuple(getattr(result, "warnings", ()) or ())


def _listed_warnings(case) -> tuple[str, ...]:
    """The stated warnings a digest lists: all of them, but a join's warning of its
    dropped keys, which its dropped sentence states in words."""
    result = case.kwargs.get("result") or getattr(case.kwargs.get("summary"), "result", None)
    if isinstance(result, JoinFacts):
        dropped = row_ops._dropped_warning(
            result.left_dropped_key_count, result.right_dropped_key_count
        )
        return tuple(warning for warning in _stated_warnings(case) if warning != dropped)
    return _stated_warnings(case)


_WARNED = [case for case in _ALL_CASES if _stated_warnings(case)]


def _listed_under_warnings(digest: str) -> tuple[str, ...]:
    """The lines a digest lists under its `warnings:` heading, read off the page."""
    lines = digest.splitlines()
    if "warnings:" not in lines:
        return ()
    listed = lines[lines.index("warnings:") + 1 :]
    return tuple(line.removeprefix("  - ") for line in listed if line.startswith("  - "))


@pytest.mark.parametrize("case", _WARNED, ids=[case.id for case in _WARNED])
def test_the_stated_caveats_are_the_lines_a_digest_lists_under_warnings(case) -> None:
    """A run_steps step line carries the caveats its digest lists, which the analysis
    runner sends in `_meta` from `stating_caveats`."""
    with stating_caveats() as caveats:
        digest = case.render(**case.kwargs)

    assert tuple(caveats) == _listed_under_warnings(digest)
    assert tuple(caveats) == tuple(map(truncate_value, _listed_warnings(case)))


def test_a_digest_listing_no_caveat_states_none() -> None:
    [case] = [case for case in _ALL_CASES if not _stated_warnings(case)][:1]

    with stating_caveats() as caveats:
        digest = case.render(**case.kwargs)

    assert caveats == []
    assert _listed_under_warnings(digest) == ()


# Gate 3: the two named regressions ------------------------------------------------


@pytest.mark.parametrize(
    "pair", FRAME_PAIRS, ids=[f"{pair.lean_id}_vs_{pair.fat_id}" for pair in FRAME_PAIRS]
)
def test_frame_pairs_hold_digest_size_steady_while_the_frame_grows(
    pair, measurements: dict[str, dict[str, Any]]
) -> None:
    """A digest whose length tracks the size of `AggregateResult.frame` is a
    leak: `render_aggregate_digest` must never read it."""
    lean, fat = measurements[pair.lean_id], measurements[pair.fat_id]
    assert lean["digest_chars"] == fat["digest_chars"], (
        f"{pair.lean_id!r} and {pair.fat_id!r} carry the same group_summaries behind "
        f"wildly different frames, but rendered {lean['digest_chars']} vs "
        f"{fat['digest_chars']} chars -- the digest is leaking frame material it should "
        f"never read. Regenerate the baseline if you're unsure this is a regression: "
        f"{_REGENERATE}"
    )


def test_content_past_the_group_cap_costs_at_most_the_headers_own_digit_growth() -> None:
    """A special case, not the general property (see the next test for
    that): when the magnitude-picked 20 entries happen to carry the same
    digit width at every count, content past the cap really does cost
    nothing extra, and the two digests differ only by the header's own
    group-count digits -- here, not at all, since 25 and 30 are both two
    digits. `digest_corpus.py`'s own `capped_25_groups`/`capped_30_groups`
    cases use a shared 3-digit value band (`offset=100`) specifically to
    hold the picked entries' own digit width constant and isolate this
    case.
    """
    twenty_five_case = next(case for case in CASES if case.id == "capped_25_groups")
    thirty_case = next(case for case in CASES if case.id == "capped_30_groups")
    twenty_five = twenty_five_case.render(**twenty_five_case.kwargs)
    thirty = thirty_case.render(**thirty_case.kwargs)
    assert len(twenty_five) == len(thirty), (
        "a 30-group result should cost the same digest size as a 25-group result once "
        f"both exceed the cap, when the picked entries' own digit width is held constant -- "
        f"got {len(twenty_five)} vs {len(thirty)} chars. Regenerate the baseline: {_REGENERATE}"
    )


def test_content_past_the_group_cap_grows_by_a_bounded_amount() -> None:
    """The general property `_capped`'s magnitude selection actually gives,
    for `digest_corpus.py`'s own `wide_band_*_groups` cases (no digit-width
    trick -- real ascending values from `offset=0`): as `count` grows from
    25 to 1000 to 100000, the top-20-by-magnitude entries `_capped` picks
    carry more digits each time (5..24, then 980..999, then 99980..99999),
    so the rendered digest is NOT the same size at every count the way the
    previous test's held-constant-width pair is. `truncation_note`'s own
    fixed text costs nothing extra regardless of count -- this growth comes
    from which entries survive the cap and how wide they are, not from the
    note. The real guarantee is a *bounded* cost, not an *exactly zero*
    one: growth stays small relative to `CEILING` even across a 4000x count
    increase, which is what actually protects the budget.
    """
    small = next(case for case in CASES if case.id == "wide_band_25_groups")
    medium = next(case for case in CASES if case.id == "wide_band_1000_groups")
    large = next(case for case in CASES if case.id == "wide_band_100000_groups")
    small_chars = len(small.render(**small.kwargs))
    medium_chars = len(medium.render(**medium.kwargs))
    large_chars = len(large.render(**large.kwargs))

    assert small_chars < medium_chars < large_chars, (
        "content past the cap should grow, not stay flat, as the candidate pool widens "
        f"-- got {small_chars}, {medium_chars}, {large_chars} chars for 25/1000/100000 "
        f"groups. Regenerate the baseline if this is a deliberate change: {_REGENERATE}"
    )
    # Generous relative to the measured growth (117 chars, 1158 -> 1275,
    # across a 4000x count increase from 25 to 100000 groups): this catches
    # a real leak (an uncapped loop, a truncation note that starts
    # repeating per-entry), not the legitimate few-character-per-digit
    # growth magnitude selection causes.
    bound = 500
    assert large_chars - small_chars <= bound, (
        f"content past the cap grew by {large_chars - small_chars} chars from 25 to 100000 "
        f"groups, over the {bound}-char bound this test allows for legitimate digit-width "
        f"growth -- looks like a real leak, not the expected bounded cost. Regenerate the "
        f"baseline if you're sure this is deliberate: {_REGENERATE}"
    )
    assert large_chars <= CEILING, (
        f"{large_chars} chars exceeds the ceiling of {CEILING} even with the bounded-cost "
        "property holding -- CEILING itself needs revisiting."
    )
