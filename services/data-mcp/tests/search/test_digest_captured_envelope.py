"""A real `/api/search/resolve` envelope, pinned against a captured fixture.

Every other digest test (`test_digest.py`, `digest_corpus.py`) builds its envelopes by
hand, so none of them would notice apis changing the resolve door's wire shape.
This file reads a genuine response instead.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from data_mcp.search.answer import render_answer
from data_mcp.search.digest import render_digest

_FIXTURES = Path(__file__).parent.parent / "fixtures"


def _load_captured_envelope(
    name: str = "definitions/resolve_population_guatemala.json",
) -> dict[str, Any]:
    return json.loads((_FIXTURES / name).read_text())


def test_captured_envelope_renders_to_the_pinned_digest() -> None:
    """`resolve_population_guatemala.json` is a real `/api/search/resolve` response,
    captured against a checkout of the apis repository at commit `ed164c1e`, the
    commit the dev deployment runs, for the parsed-door query "population for
    Guatemala since 2010" (issue 212's own query). This is the same round trip
    that produced `spec_ed5b608a610cdc5a4bc703cf7d1bc2d0`, the spec_id the issue
    reports an unpinned mint refusing on `over_ceiling`.

    The fixture is converted to the wire without a member list: `resolved.stat_vars`
    carries the counts, `served_count` and the spec-level `data_date_range` the
    recorded item stated.

    `render_digest` states the measure beside the spec_id, naming no member and
    no count. The read elects no source, so the digest names every source and
    method it could be narrowed to. The rendered-digest assertion below pins what
    the digest produces from this envelope, so a later change to sentence,
    coverage or facet-option rendering shows up here as a diff against real bytes,
    not just against a hand-authored corpus case.
    """
    envelope = _load_captured_envelope()

    part = envelope["parts"][0]
    assert part["status"] == "definite"
    spec = part["spec"]
    assert spec["spec_id"] == "spec_ed5b608a610cdc5a4bc703cf7d1bc2d0"

    resolved = spec["resolved"]
    stat_vars = resolved["stat_vars"]
    assert stat_vars == {
        "member_count": 1,
        "member_count_exact": True,
        "served_count": 1,
        "data_date_range": {"start": "1960", "end": "2024"},
    }

    rendered = render_digest(envelope)
    assert rendered == (
        '"Total population in Guatemala, since 2010, according to World Development '
        'Indicators, Wikidata Population, and Subnational Demographics Stats."  '
        "[spec_ed5b608a610cdc5a4bc703cf7d1bc2d0]\n"
        "Confidence high\n"
        "Measure: Total population.\n"
        "Sources: WorldDevelopmentIndicators (dc/base/WorldDevelopmentIndicators); "
        "Subnational_Demographics_Stats (dc/base/Subnational_Demographics_Stats); "
        "WikidataPopulation (dc/base/WikidataPopulation).\n"
        "Methods: World Bank Subnational Population Estimates "
        "(WorldBankSubnationalPopulationEstimate); WikidataPopulation.\n"
        'get_data fetches one with scope.facets {"provenance": {"ref": "<dcid>"}}.'
    )


def test_captured_aid_envelope_names_the_elected_measure_and_its_sibling() -> None:
    """`resolve_aid_france_kenya.json` is a real dev resolve response whose spec carries
    `measure_label` and one `alternative_measures` entry (its `comment` says how it was
    recorded). The digest names the elected measure and the sibling's own spec_id, so a
    model can offer net disbursements and fetch it.
    """
    envelope = _load_captured_envelope("definitions/resolve_aid_france_kenya.json")

    assert render_digest(envelope) == (
        "\"France's gross disbursements to Kenya for official development assistance, "
        '1978 to 2024. Current US dollars · OECD DAC2a."  '
        "[spec_85bd3b844a3a080e524ee49dfd344bba]\n"
        "Confidence medium\n"
        "Measure: gross disbursements (official development assistance).\n"
        "Counted as gross disbursements; other counts: net disbursements "
        "[spec_c67524ce5da3bfd4d94994a76c560b28].\n\n"
        "No aid type was named, so the answer covers official development assistance.\n\n"
        "No time_text was given; the answer was resolved across every period with data.\n\n"
        "Skills for these results; load the relevant ones with `get_skill` (argument"
        " `skill_id`) alongside `get_data`, so you have more context before formulating your reply:\n"
        "- oda-dac2a: Context for working with the OECD DAC2A table, ODA disbursements by "
        "donor and recipient country or region. Covers its measures, multilateral agencies "
        "reporting…"
    )


_POINTER = 'To see what DFO holds and how each dataset is made, call `describe` with ref "sources".'


def test_captured_congo_to_congo_refusal_lists_each_ambiguous_entity_by_number() -> None:
    """`resolve_aid_congo_to_congo.json` is a real dev `entity_ambiguous` refusal with two
    groups sharing the text "Congo" (its `comment` says how it was recorded). The digest
    keeps the groups apart by number and role and names each candidate's dcid, so a model
    can resend the right row with the dcid the user picks. Search's own sentence, which
    names the candidates without a dcid, is left out.
    """
    envelope = _load_captured_envelope("definitions/resolve_aid_congo_to_congo.json")

    assert render_digest(envelope) == (
        'Entity 1, "Congo" (provider), could mean Congo [DRC] (country/COD) '
        "or Congo [Republic] (country/COG).\n\n"
        'Entity 2, "Congo" (recipient), could mean Congo [DRC] (country/COD) '
        "or Congo [Republic] (country/COG).\n\n"
        "Ask the user which one each entity means, then resend each entity with the chosen "
        "dcid as `dcid`, keeping its `text` and `role`."
    )


def test_captured_congo_refusal_of_one_entity_asks_which_one_the_user_means() -> None:
    """`resolve_oda_congo_one.json` is a real `entity_ambiguous` refusal with one group
    (its `comment` says how it was recorded): no number, the role as the noun for the
    side's members, and no reason code."""
    envelope = _load_captured_envelope("definitions/resolve_oda_congo_one.json")

    digest = render_digest(envelope, sources_pointer=_POINTER)

    assert digest == (
        '"Congo" (recipient) could mean Congo [DRC] (country/COD) '
        "or Congo [Republic] (country/COG).\n\n"
        "Ask the user which one they mean, then resend that entity with the chosen dcid as "
        "`dcid`, keeping its `text` and `role`."
    )
    assert render_answer(envelope)["parts"][0]["status"] == "no_data"


def test_captured_unmatched_variable_ends_with_the_exit_and_the_pointer() -> None:
    """`resolve_lighthouses_malawi.json` is a real `variable_not_resolved` refusal that
    offers nothing nearby (its `comment` says how it was recorded)."""
    envelope = _load_captured_envelope("definitions/resolve_lighthouses_malawi.json")

    digest = render_digest(envelope, sources_pointer=_POINTER)

    assert "(reason:" not in digest
    assert digest.split("\n\n") == [
        'Could not match "number of lighthouses" to a supported indicator. Try a different '
        "wording or a related indicator.",
        f"If no wording fits, tell the user DFO does not hold this. {_POINTER}",
    ]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "resolve_who_health_per_head.json",
            "A same-variable match exists [spec_b0a90d4638992405c23dfb6899613bd8] but WHO "
            "has no data on it for Kenya, Liberia, and Niger. Search again without the "
            "source, or for another indicator from it.",
        ),
        (
            "resolve_dac2a_net_humanitarian.json",
            "Not in the asked source; another may have it. Search again without the "
            f"source. {_POINTER}",
        ),
        (
            "resolve_teachers_nauru.json",
            "A same-variable match exists [spec_1f6bfbe8edcb52e8c0c3529c5ba9dd2a] but this "
            "one series has no data for Nauru; that says nothing of other series.",
        ),
    ],
    ids=["source-flagged", "source-nothing", "one-series"],
)
def test_captured_refusal_speaks_only_for_what_was_checked(name: str, expected: str) -> None:
    """Each fixture is a refusal of data DFO holds elsewhere (its `comment` says how)."""
    envelope = _load_captured_envelope(f"definitions/{name}")

    digest = render_digest(envelope, sources_pointer=_POINTER)

    assert expected in digest.split("\n\n") or f"\n\n{expected}\n" in digest
    assert "DFO does not hold" not in digest


def test_captured_skill_of_an_equivalent_reading_is_not_listed() -> None:
    """`resolve_gdp_per_capita_east_africa.json` elects World Development Indicators,
    which names no skill, while its `skills` map carries `imf-weo` for an equivalent
    reading on the IMF WEO that no digest renders (its `comment` says how it was
    recorded)."""
    envelope = _load_captured_envelope("definitions/resolve_gdp_per_capita_east_africa.json")

    assert "imf-weo" in envelope["skills"]
    assert "imf-weo" not in render_digest(envelope)
    assert "skills" not in render_answer(envelope)
