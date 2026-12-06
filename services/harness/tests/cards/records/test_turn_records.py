"""Tests for `harness.turn_records`: plan records and search readings, and their text.

The fixture holds two compiled plans from recorded Studio sessions (their
`stat_var_member_count` as recorded, converted to the plan model that keeps
no member list) and the `search` and `fetch` tool outputs of two recorded
turns.
"""

from __future__ import annotations

import copy
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

import pytest
from harness.cards.plan_card.display import requirement_rows
from harness.cards.records.chips import ScopeChip, basis_line, chip_kept, scope_chips, stored_count
from harness.cards.records.plan import PlanAsk, PlanRecord
from harness.cards.records.prices import (
    NoPriceDefault,
    PriceDefault,
    open_prices,
    price_default,
    prices_form,
)
from harness.cards.records.search import refusals_in_force
from harness.cards.records.text import (
    CandidateReading,
    SearchReading,
    SiblingReading,
    WindowReading,
    loose_match_notes,
    measure_choice_text,
    part_name,
    render_readings,
)
from harness.pipeline.contracts import reading_facts
from harness.plan.model.decisions import Decision, DecisionFixes, ResolvedBy, search_pin_slot
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.model.requirements import AskAnswer, Decline, UnsupportedOperation
from harness.plan.model.text import CUT_MARKER
from harness.plan.search.scope_choices import (
    REASON_COPY,
    SERVED_OTHERWISE,
    ScopeReasonCode,
    ServedComponent,
    ServedRole,
    ServedScope,
    served_facts,
)
from harness.plan.state.plan_slots import RefusedSpec
from harness.wire.units import UnitChoice, UnitPrices

from ...split_plan import SPEC_DEBT, stored_split_plan

_FIXTURE = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "turn_records_recorded.json").read_text()
)

_SEARCHED_SPEC = "spec_6d04429386509f8f28af0a969ffa478b"
_BILATERAL_SPEC = "spec_4b23d29a5d384574e1a40d2ffb22e952"
_IMPUTED_SPEC = "spec_d483f9b9d15fc52a1e1652ca32546c96"


def _plan(name: str) -> Plan:
    return Plan.model_validate(_FIXTURE["plans"][name])


def _readings(name: str) -> list[SearchReading]:
    """The turn's readings in call order, each with the outcome of a later fetch of its spec_id."""
    readings: list[SearchReading] = []
    for call in _FIXTURE["searches"][name]:
        output = call["output"]
        if call["tool"] == "search":
            skills = [skill["id"] for skill in output.get("skills") or []]
            readings += [SearchReading.from_part(part, skills=skills) for part in output["parts"]]
        else:
            readings = [
                reading.with_fetch(output) if reading.spec_id == output["spec_id"] else reading
                for reading in readings
            ]
    return readings


_TOP_DONORS = """\
Plan {revision} (approved), status approved: "top donors to guatemala since 2020"
period 2020-2023, assumed by the planner (decision time_period)
decisions:
- time_period = 2020-2023 [planner_default]: Captures the most recent complete reporting years for official development finance data.
- measure_choice = official development assistance [planner_default]: Official development assistance (ODA) is the standard international metric for aid flows.
- ranking_scope = all reporting donors in the population [planner_default]: Evaluating all reporting donors gives a complete view of aid to Guatemala.
- ranking_limit = top 10 donors [planner_default]: A top 10 ranking provides a detailed yet concise overview of the leading donors.
- aggregation_method = cumulative sum across years [planner_default]: Summing across the 2020-2023 window reflects the total volume of assistance provided since 2020.
sources:
- spec_fd8b7635d17fe5f552ae2f31b6c78b89 OECD Creditor Reporting System (CRS) for official development assistance; data 2020-2023 (exact) within the years asked; family of 489 StatVars; from translator
outputs: top_donors
steps:
- guatemala_oda: Fetch official development assistance for Guatemala and all 67 donors (spec_fd8b7635d17fe5f552ae2f31b6c78b89, sum)
- top_donors: Rank the top 10 donors by the total of official development assistance [failed]"""

_JOIN = """\
Plan {revision} (not approved), status pending_approval: "Total aid (sum of bilateral ODA and imputed multilateral ODA) from France to Guatemala from 2010 to 2023"
period 2010-2023, as the requirements state it, no period decision
decisions:
- bilateral_source = OECD Creditor Reporting System (CRS) [planner_default]: Use OECD Creditor Reporting System (CRS) bilateral ODA dataset from earlier context.
- imputed_source = ONE Imputed Multilateral Sectors [planner_default]: Use ONE Imputed Multilateral Sectors dataset from earlier context.
- combining_method = join [planner_default]: Join the bilateral ODA and imputed multilateral ODA series into one combined frame across common years.
warnings:
- window_short on imputed_multilateral_oda: the source covers 2011-2023, the requirement asks for 2010-2023
sources:
- spec_4b23d29a5d384574e1a40d2ffb22e952 OECD Creditor Reporting System (CRS) for official development assistance; data 2010-2023 (exact) within the years asked; family of 57 StatVars; from search
- spec_d483f9b9d15fc52a1e1652ca32546c96 ONE Imputed Multilateral Sectors for official development assistance, imputed multilateral ODA; data 2011-2023 (exact) within the years asked; family of 133 StatVars; from translator
outputs: joined_oda
steps:
- bilateral_oda: Fetch official development assistance for France and Guatemala (spec_4b23d29a5d384574e1a40d2ffb22e952, sum)
- imputed_multilateral_oda: Fetch official development assistance, imputed multilateral ODA for France and Guatemala (spec_d483f9b9d15fc52a1e1652ca32546c96, sum)
- joined_oda: Join official development assistance with official development assistance, imputed multilateral ODA"""


def _top_donors() -> tuple[Plan, PlanRecord]:
    plan = _plan("guatemala_top_donors").approve(at=datetime.now(UTC))
    record = PlanRecord.from_plan(plan, searched={_SEARCHED_SPEC}, failed_steps={"top_donors"})
    return plan, record


def _join() -> tuple[Plan, PlanRecord]:
    plan = _plan("france_guatemala_join")
    record = PlanRecord.from_plan(plan, searched={_BILATERAL_SPEC})
    return plan, record


@pytest.mark.parametrize(("build", "golden"), [(_top_donors, _TOP_DONORS), (_join, _JOIN)])
def test_plan_record_renders_a_recorded_plan_whole(build: Any, golden: str) -> None:
    plan, record = build()
    assert record.revision == plan_revision(plan)
    assert record.render(budget=10_000) == golden.format(revision=record.revision[:12])


def test_plan_record_states_period_basis_failed_step_and_family_count() -> None:
    _, top_donors = _top_donors()
    _, join = _join()

    assert [(p.start, p.end, p.assumed, p.decision) for p in top_donors.periods] == [
        (2020, 2023, True, "time_period")
    ]
    assert [(p.start, p.end, p.assumed, p.decision) for p in join.periods] == [
        (2010, 2023, False, None)
    ]
    assert [step.id for step in top_donors.steps if step.failed] == ["top_donors"]
    assert top_donors.approved_revision == top_donors.revision
    # The fixture lists three members; the family is counted as search confirmed it.
    assert [(s.spec_id, s.members, s.origin) for s in join.sources] == [
        (_BILATERAL_SPEC, 57, "search"),
        (_IMPUTED_SPEC, 133, "translator"),
    ]
    assert [w.code for w in join.warnings] == ["window_short"]


@pytest.mark.parametrize(
    ("requested_window", "coverage_source", "fact"),
    [
        (
            {"kind": "range", "start_year": 2020, "end_year": 2023},
            "requested",
            "data 2020-2023 (exact) within the years asked",
        ),
        ({"kind": "all"}, "coverage", "coverage 2020-2023 (exact)"),
        # One end named: the end year is the source's own, as `_window` reads it.
        ({"kind": "range", "start_year": 2020}, "coverage", "coverage 2020-2023 (exact)"),
        # A range the coverage spills past does not bound it.
        (
            {"kind": "range", "start_year": 2021, "end_year": 2023},
            "coverage",
            "coverage 2020-2023 (exact)",
        ),
    ],
)
def test_a_source_window_inside_the_years_asked_never_reads_as_its_coverage(
    requested_window: dict[str, Any], coverage_source: str, fact: str
) -> None:
    raw = copy.deepcopy(_FIXTURE["plans"]["guatemala_top_donors"])
    (source,) = raw["workflow"]["sources"]
    source["identity"]["requested_window"] = requested_window

    record = PlanRecord.from_plan(Plan.model_validate(raw))

    assert [s.coverage_source for s in record.sources] == [coverage_source]
    assert f"; {fact};" in record.render(budget=10_000)


@pytest.mark.parametrize("budget", range(150, 1800, 50))
def test_plan_record_render_fits_its_budget_and_repeats(budget: int) -> None:
    _, record = _top_donors()
    text = record.render(budget=budget)
    assert len(text) <= budget
    assert text == record.render(budget=budget)


def test_plan_record_folds_steps_but_keeps_outputs_and_the_failed_step() -> None:
    plan, _ = _join()
    record = PlanRecord.from_plan(plan, failed_steps={"bilateral_oda"})
    full = record.render(budget=10_000)
    # One character short of the whole render: only the first level applies.
    text = record.render(budget=len(full) - 1)

    step_lines = text.split("steps:\n")[1].splitlines()
    assert step_lines[0].startswith("- bilateral_oda:")
    assert step_lines[0].endswith("[failed]")
    assert step_lines[1].startswith("- joined_oda:")
    assert step_lines[2] == "- and 1 more step"
    assert "window_short on imputed_multilateral_oda" in text


_DECLINE = Decline(
    ask="the total of bilateral and imputed multilateral aid",
    code=UnsupportedOperation.CALCULATION_OVER_COMBINED,
)
_DECLINE_LINE = "- the total of bilateral and imputed multilateral aid [calculation_over_combined]"


def test_plan_record_carries_what_the_plan_declined() -> None:
    plan = _plan("france_guatemala_join")
    plan = plan.model_copy(update={"declined": (_DECLINE,)})

    record = PlanRecord.from_plan(plan)

    assert record.declined == (_DECLINE,)
    assert _DECLINE_LINE in record.render(budget=10_000).splitlines()


def test_plan_record_digest_line_states_period_assumptions_sources_and_declines() -> None:
    _, top_donors = _top_donors()
    _, joined = _join()
    declined = joined.model_copy(update={"declined": (_DECLINE,)})

    top_line = top_donors.digest_line().split(" | ")
    join_line = declined.digest_line().split(" | ")

    assert top_line[0] == "period 2020-2023, assumed by the planner (decision time_period)"
    assert top_line[1].startswith("assumed: time_period = 2020-2023: Captures the most recent")
    assert top_line[-1] == (
        "sources: spec_fd8b7635d17fe5f552ae2f31b6c78b89 OECD Creditor Reporting System (CRS); "
        "data 2020-2023 (exact) within the years asked; family of 489 StatVars; from translator"
    )
    assert join_line[0] == "period 2010-2023, as the requirements state it, no period decision"
    assert _BILATERAL_SPEC in join_line[2] and _IMPUTED_SPEC in join_line[2]
    assert join_line[-1] == (
        "not computed: the total of bilateral and imputed multilateral aid "
        "[calculation_over_combined]"
    )


def test_plan_record_reads_each_source_no_search_returned() -> None:
    _, top_donors = _top_donors()
    _, joined = _join()
    observed_at = datetime(2026, 10, 5, tzinfo=UTC)

    (translated,) = top_donors.source_readings(observed_at=observed_at)
    (imputed,) = joined.source_readings(observed_at=observed_at)

    assert (translated.spec_id, translated.origin) == (
        "spec_fd8b7635d17fe5f552ae2f31b6c78b89",
        "translator",
    )
    assert translated.window == WindowReading(start=2020, end=2023, source="requested")
    assert (translated.coverage_kind, translated.observed_at) == ("exact", observed_at)
    assert (imputed.spec_id, imputed.origin, imputed.text) == (
        _IMPUTED_SPEC,
        "translator",
        "official development assistance, imputed multilateral ODA",
    )


def test_a_later_turns_reading_of_a_source_states_how_it_is_counted() -> None:
    """A translator-found source offering net beside gross reaches a later
    turn's ledger, through the stored record, with both counts and the net
    spec_id. A price alternative is listed under other prices."""
    raw = copy.deepcopy(_FIXTURE["plans"]["guatemala_top_donors"])
    (source,) = raw["workflow"]["sources"]
    net, constant = "spec_" + "e" * 32, "spec_" + "f" * 32
    source["elected_measure"] = {
        "label": "gross disbursements",
        "alternatives": [
            {"spec_id": net, "label": "net disbursements", "axis": "what"},
            {"spec_id": constant, "label": "constant prices", "axis": "unit"},
        ],
    }
    stored = PlanRecord.from_plan(Plan.model_validate(raw)).model_dump(mode="json")

    readings = PlanRecord.model_validate(stored).source_readings(
        observed_at=datetime(2026, 10, 10, tzinfo=UTC)
    )
    rendered = render_readings(readings, budget=10_000)

    assert (
        f"   counted as gross disbursements; other counts: net disbursements [{net}]; "
        f"other prices: constant prices [{constant}]"
    ) in rendered.text.splitlines()
    assert rendered.other_counts == (net,)


def test_a_search_pin_decision_is_left_out_of_the_record_and_the_card() -> None:
    joined = _plan("france_guatemala_join")
    slot = search_pin_slot(_BILATERAL_SPEC)
    pin = Decision(
        slot=slot,
        description="Whether to pin the source a search settled on.",
        options=(f"pin {_BILATERAL_SPEC}", "leave the source unpinned"),
        chosen=f"pin {_BILATERAL_SPEC}",
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        rationale="A search this turn settled on this source for the measure.",
        fixes=DecisionFixes(source_spec_id=_BILATERAL_SPEC),
    )
    plan = joined.model_copy(
        update={
            "decisions": (*joined.decisions, pin),
            "evidence_requirements": tuple(
                r.model_copy(update={"decision_ids": (*r.decision_ids, slot)})
                if r.id == "bilateral_oda"
                else r
                for r in joined.evidence_requirements
            ),
        }
    )

    record = PlanRecord.from_plan(plan)

    assert [d.slot for d in record.decisions] == [d.slot for d in joined.decisions]
    decisions = record.render(budget=10_000).split("decisions:")[1].split("warnings:")[0]
    assert "spec_" not in decisions
    assert all(slot not in row["decision_ids"] for row in requirement_rows(plan))


_GROSS = ("gross disbursements", "net disbursements")


@pytest.mark.parametrize(
    ("imputed_options", "imputed_chosen", "listed"),
    [
        (_GROSS, "gross disbursements", "bilateral"),
        (("net disbursements", "gross disbursements"), "gross disbursements", "bilateral"),
        (_GROSS, "net disbursements", "both"),
        (("gross disbursements", "commitments"), "gross disbursements", "bilateral"),
        (("commitments", "gross disbursements"), "commitments", "both"),
    ],
    ids=[
        "same choice",
        "same choice, net elected",
        "different chosen",
        "different options",
        "different chosen and options",
    ],
)
def test_search_pins_making_one_choice_list_one_decision(
    imputed_options: tuple[str, ...], imputed_chosen: str, listed: str
) -> None:
    """A numerator and a denominator pin counted the same way list one decision,
    the one the user settled, and each requirement cites it, whatever other
    counts each source offers. Pins whose choices differ list one decision
    each."""
    joined = _plan("france_guatemala_join")
    bilateral, imputed = search_pin_slot(_BILATERAL_SPEC), search_pin_slot(_IMPUTED_SPEC)
    pins = {
        "bilateral_oda": Decision(
            slot=bilateral,
            description="How the flow is counted.",
            options=_GROSS,
            chosen="gross disbursements",
            resolved_by=ResolvedBy.USER,
            rationale="The user's question named gross disbursements.",
            fixes=DecisionFixes(source_spec_id=_BILATERAL_SPEC),
        ),
        "imputed_multilateral_oda": Decision(
            slot=imputed,
            description="How the flow is counted.",
            options=imputed_options,
            chosen=imputed_chosen,
            resolved_by=ResolvedBy.PLANNER_DEFAULT,
            rationale="Search elected gross disbursements for this source.",
            fixes=DecisionFixes(source_spec_id=_IMPUTED_SPEC),
        ),
    }
    plan = joined.model_copy(
        update={
            "decisions": (*joined.decisions, *reversed(pins.values())),
            "evidence_requirements": tuple(
                r.model_copy(update={"decision_ids": (*r.decision_ids, pins[r.id].slot)})
                if r.id in pins
                else r
                for r in joined.evidence_requirements
            ),
        }
    )

    record = PlanRecord.from_plan(plan)

    expected = [bilateral] if listed == "bilateral" else [imputed, bilateral]
    assert [d.slot for d in record.decisions][len(joined.decisions) :] == expected
    cited = {row["id"]: row["decision_ids"] for row in requirement_rows(plan)}
    for requirement, pin in pins.items():
        assert cited[requirement][-1] == (bilateral if listed == "bilateral" else pin.slot)
    shown = {d.slot for d in record.decisions}
    assert all(slot in shown for slots in cited.values() for slot in slots)


def test_plan_record_maps_each_ask_to_its_output_steps_or_its_decline() -> None:
    plan = _plan("france_guatemala_join").model_copy(
        update={
            "asks": ("bilateral and multilateral aid side by side", _DECLINE.ask),
            "answered": (AskAnswer(ask=0, outputs=("joined_oda",)),),
            "declined": (_DECLINE.model_copy(update={"ask_ref": 1}),),
        }
    )

    record = PlanRecord.from_plan(plan)

    assert record.asks == (
        PlanAsk(ask="bilateral and multilateral aid side by side", outputs=("joined_oda",)),
        PlanAsk(
            ask=_DECLINE.ask,
            declined=UnsupportedOperation.CALCULATION_OVER_COMBINED,
            not_computed=_DECLINE.ask,
        ),
    )
    assert record.declined == ()
    lines = record.render(budget=10_000).splitlines()
    assert '- 0 "bilateral and multilateral aid side by side": answered by joined_oda' in lines
    assert f'- 1 "{_DECLINE.ask}": not computed [calculation_over_combined]' in lines
    assert f"not computed: {_DECLINE.ask} [calculation_over_combined]" in record.digest_line()


def test_plan_record_states_what_an_ask_answered_in_part_leaves_out() -> None:
    part = "a total over the two series combined"
    plan = _plan("france_guatemala_join").model_copy(
        update={
            "asks": (_DECLINE.ask,),
            "answered": (AskAnswer(ask=0, outputs=("joined_oda",)),),
            "declined": (_DECLINE.model_copy(update={"ask": part, "ask_ref": 0}),),
        }
    )

    record = PlanRecord.from_plan(plan)

    assert record.asks == (
        PlanAsk(
            ask=_DECLINE.ask,
            outputs=("joined_oda",),
            declined=UnsupportedOperation.CALCULATION_OVER_COMBINED,
            not_computed=part,
        ),
    )
    lines = record.render(budget=10_000).splitlines()
    assert (
        f'- 0 "{_DECLINE.ask}": answered by joined_oda; not computed "{part}" '
        "[calculation_over_combined]"
    ) in lines
    assert f"not computed: {part} [calculation_over_combined]" in record.digest_line()


def test_plan_record_loses_steps_then_measures_then_sources_before_any_decision() -> None:
    _, joined = _join()
    record = joined.model_copy(
        update={
            "steps": joined.steps * 15,
            "sources": joined.sources * 6,
            "declined": (_DECLINE,),
        }
    )
    full = record.render(budget=100_000)
    reached_the_cut = False
    for budget in range(300, len(full), 20):
        text = record.render(budget=budget)
        assert len(text) <= budget
        steps_listed = any(f"- {step.id}: " in text for step in record.steps)
        sources_listed = any(f"- {source.spec_id} " in text for source in record.sources)
        measures_listed = " for official development assistance;" in text
        kept = all(f"- {d.slot} = {d.chosen} [" in text for d in record.decisions) and all(
            f"- {w.code} on {w.requirement_id}" in text for w in record.warnings
        )
        assert not kept or _DECLINE_LINE in text
        assert not measures_listed or sources_listed
        if sources_listed and not measures_listed:
            assert not steps_listed
        whole = all(
            f"[{d.resolved_by.value}]: {d.rationale}\n" in text + "\n" for d in record.decisions
        )
        if not (kept and whole):
            assert not (steps_listed or sources_listed)
        reached_the_cut |= kept and text.endswith(CUT_MARKER)
    assert reached_the_cut


_KENYA = """\
Search readings (oldest first):
1. "aid by sector" no_data
   warnings: retrieval_score_weak, time_text_not_parsed, !role_text_not_recognised, skills_not_matchable
2. "official development assistance by sector" definite spec_ab788eeca3bf5fc6bddb31cef15936e3
   Gross disbursements (nominal; US dollar) for official development assistance to Kenya, latest values, 1990 to 2024, according to OECD Creditor Reporting System (CRS). In 2024, the latest year with data, there are 1,852 observations across 1,852 series, covering 75 donors and 1 recipient. No year was named.
   wide
   warnings: retrieval_score_weak, role_scope_defaulted
   fetched: 2982 observations, 1990\u20132024 · OECD Creditor Reporting System (CRS) · 2982 series
3. "aid by sector" definite spec_171f6e6af278db843fb67e29ec117d20
   Gross disbursements (nominal; US dollar) for social infrastructure and services, economic infrastructure and services, productive sector, commodity aid and general programme assistance, multisector, humanitarian aid, administrative costs of donors, unallocated and unspecified, action relating to debt, and support for refugees and asylum seekers in donor countries for official development assistance to Kenya, latest values, 1990 to 2024, according to OECD Creditor Reporting System (CRS). In 2024, the latest year with data, there are 1,852 observations across 1,852 series, covering 75 donors and 1 recipient. No year was named.
   wide
   warnings: retrieval_score_weak, role_scope_defaulted
   fetched: 2982 observations, 1990\u20132024 · OECD Creditor Reporting System (CRS) · 2982 series
4. "official development assistance" definite spec_ab788eeca3bf5fc6bddb31cef15936e3
   Gross disbursements (nominal; US dollar) for official development assistance to Kenya, latest values, 1990 to 2024, according to OECD Creditor Reporting System (CRS). In 2024, the latest year with data, there are 1,852 observations across 1,852 series, covering 75 donors and 1 recipient. No year was named.
   wide
   warnings: retrieval_score_weak, role_scope_defaulted
Skills named (* = already read): oda-crs*, oda-concepts, oda-dataset-selection"""

_FRANCE = """\
Search readings (oldest first):
1. "bilateral official development assistance" candidates
   candidate spec_75ddf108608eadff0b7918ae26e529c7 Outbound official development assistance (ODA) from OECD-DAC countries on grant equivalent basis (united states dollars at constant prices) in France and Guatemala, 2018 to 2023, according to SDG Global Database. This series starts in 2018.
   candidate spec_8517f68e739983ff59327b2becb2d0f4 Net outbound official development assistance (ODA) from OECD-DAC countries (united states dollars at constant prices) in France and Guatemala, 2010 to 2023, according to SDG Global Database.
   warnings: retrieval_score_weak, direction_discarded, query_qualifier_dropped
2. "official development assistance" definite spec_4b23d29a5d384574e1a40d2ffb22e952
   Gross disbursements (nominal; US dollar) for official development assistance to Guatemala from France, 2010 to 2023, according to OECD Creditor Reporting System (CRS). In 2023, the latest year with data in the years asked, there are 15 observations across 15 series, covering 1 donor and 1 recipient. The question names 2010 to 2023. These counts are for 2023 alone.
   window 2010-2023 (requested); wide
   warnings: retrieval_score_weak
   fetched: 14 observations, 2010\u20132023 · OECD Creditor Reporting System (CRS)
Skills named (* = already read): oda-crs*"""


@pytest.mark.parametrize(
    ("name", "golden"), [("kenya_sectors", _KENYA), ("france_bilateral", _FRANCE)]
)
def test_readings_render_recorded_search_parts_whole(name: str, golden: str) -> None:
    text = render_readings(_readings(name), budget=10_000, skills_read={"oda-crs"}).text
    assert text == golden


def test_reading_keeps_the_part_facts_as_fields() -> None:
    no_data, definite, *_ = _readings("kenya_sectors")
    candidates, requested = _readings("france_bilateral")

    assert (no_data.status, no_data.spec_id) == ("no_data", None)
    assert [w.code for w in no_data.warnings][1:3] == [
        "time_text_not_parsed",
        "role_text_not_recognised",
    ]
    assert definite.skills == ("oda-crs",)
    assert definite.fetch is not None
    assert definite.fetch.summary is not None
    assert [c.spec_id for c in candidates.candidates] == [
        "spec_75ddf108608eadff0b7918ae26e529c7",
        "spec_8517f68e739983ff59327b2becb2d0f4",
    ]
    assert requested.window is not None
    assert (requested.window.start, requested.window.end, requested.window.source) == (
        2010,
        2023,
        "requested",
    )


@pytest.mark.parametrize("separate", [True, False, None])
def test_comparison_intent_survives_reading_serialization(separate: bool | None) -> None:
    part = {"variable": "fertility", "status": "definite", "spec_id": "spec_1"}
    if separate is not None:
        part["separate"] = separate
    reading = SearchReading.from_part(part)
    restored = SearchReading.model_validate_json(reading.model_dump_json())
    assert restored.separate is (separate is True)
    if separate is True:
        assert reading.model_dump(mode="json")["separate"] is True
    else:
        assert "separate" not in reading.model_dump(mode="json")


@pytest.mark.parametrize(
    ("stored", "count_of"),
    [
        ({"other_count_of": "spec_gross"}, "spec_gross"),
        ({"sibling_of": {"spec_id": "spec_gross", "axis": "what"}}, "spec_gross"),
        ({"sibling_of": {"spec_id": "spec_gross", "axis": "unit"}}, None),
    ],
    ids=["stored-before-sibling-of", "another-count", "other-prices"],
)
def test_a_stored_sibling_reading_names_the_reading_that_offered_it(
    stored: dict[str, Any], count_of: str | None
) -> None:
    """A reading stored with `other_count_of` reads as another count of the
    reading it names. A sibling on axis `unit` has no `other_count_of`."""
    reading = SearchReading.model_validate(
        {"text": "aid", "status": "chosen", "spec_id": "spec_net", **stored}
    )
    dumped = reading.model_dump(mode="json")

    assert reading.sibling_of is not None and reading.sibling_of.spec_id == "spec_gross"
    assert reading.other_count_of == count_of
    assert "other_count_of" not in dumped
    assert SearchReading.model_validate(dumped) == reading


def test_reading_reads_the_structured_fields_a_part_adds() -> None:
    part = {
        **_FIXTURE["searches"]["france_bilateral"][1]["output"]["parts"][0],
        "coverage_kind": "exact",
        "requested_window_kind": "range",
        "entity_roles": ["origin", "destination"],
        "open_entity_axes": [{"column": "origin", "members": 75}],
    }
    fetched = SearchReading.from_part(part, origin="translator").with_fetch(
        {"spec_id": part["spec_id"], "refusal": "too large", "code": "frame_too_large"}
    )
    # A stored conversation's reading holds the year counts a search once gave it.
    reading = SearchReading.model_validate(
        {
            **fetched.model_dump(mode="json"),
            "recent_years": [
                {"year": 2024, "observations": 0, "series": 0},
                {"year": 2023, "observations": 15, "series": 15},
            ],
        }
    )

    assert reading.coverage_kind == "exact"
    assert reading.roles == ("origin", "destination")
    assert [(a.column, a.members) for a in reading.open_axes] == [("origin", 75)]
    assert [(y.year, y.observations) for y in reading.recent_years] == [(2024, 0), (2023, 15)]
    assert reading.fetch is not None
    assert reading.fetch.refusal_code == "frame_too_large"
    lines = render_readings([reading], budget=10_000).text.splitlines()
    assert lines[1].endswith("(from translator)")
    assert lines[3] == (
        "   window 2010-2023 (requested); coverage exact; asked range; wide; "
        "roles donor/creditor/exporter, recipient/debtor/importer; "
        "open donor/creditor/exporter (75 members)"
    )
    assert lines[-1] == "   fetch refused: frame_too_large"


def test_a_reading_keeps_and_renders_the_years_its_read_held_back() -> None:
    """The held-back runs on a block's coverage reach the stored reading and its
    rendering, so a later turn's model sees projections exist, and whether the
    read served them."""
    runs = [
        {"kind": "partial", "source": "dfo/crs", "start_year": 2025, "end_year": 2025},
        {
            "kind": "projected",
            "served": True,
            "source": "dfo/ids",
            "start_year": 2026,
            "end_year": 2030,
        },
    ]
    block = {"spec_id": "spec_ids", "resolved": {"coverage": {"kind": "bare", "held_back": runs}}}

    reading = SearchReading.from_part(
        {"variable": "debt service", "status": "definite", "spec_id": "spec_ids"}
        | reading_facts(block)
    )
    stored = SearchReading.model_validate(reading.model_dump(mode="json"))

    assert [(run.kind, run.start_year, run.end_year) for run in stored.held_back] == [
        ("partial", 2025, 2025),
        ("projected", 2026, 2030),
    ]
    assert render_readings([stored], budget=10_000).text.splitlines()[2] == (
        "   coverage bare; held: 2025 partial, left out; held: 2026-2030 projected, served"
    )
    unheld = {**block, "resolved": {"coverage": {"kind": "bare"}}}
    assert "held_back" not in reading_facts(unheld)


def _scoped_part() -> dict[str, Any]:
    """A definite part carrying the scope choices dfo-apis wrote for it, its
    active options given readers' labels."""
    scope = json.loads(
        (
            Path(__file__).parents[4]
            / "data-mcp/tests/fixtures/scope_choices_us_health_africa.json"
        ).read_text()
    )
    labels = {
        "sector:120": "health, CRS 120 alone",
        "region:members_only": "Africa's countries only",
        "measure_basis:gross": "gross disbursements",
    }
    for choice in scope["choices"]:
        for option in choice["options"]:
            option["label"] = labels.get(option["option_id"], option["label"])
    return {
        "variable": "health aid",
        "status": "definite",
        "spec_id": scope["compiled"]["spec_id"],
        "scope": scope,
    }


def test_a_reading_keeps_its_parts_scope_choices_and_a_reading_without_stores_no_key() -> None:
    reading = SearchReading.from_part(_scoped_part())
    dumped = reading.model_dump(mode="json")
    unscoped = SearchReading.from_part({**_scoped_part(), "scope": None})

    assert reading.scope is not None
    assert [(c.axis, c.active, c.provenance) for c in reading.scope.choices] == [
        ("sector", "sector:120", "explicit"),
        ("region", "region:members_only", "carried"),
        ("measure_basis", "measure_basis:gross", "default"),
    ]
    assert SearchReading.model_validate_json(json.dumps(dumped)) == reading
    assert dumped["scope"]["base"] == _scoped_part()["scope"]["base"]
    assert "scope" not in unscoped.model_dump(mode="json")


@pytest.mark.parametrize("repinned", [False, True], ids=["searched", "compiled-again"])
@pytest.mark.parametrize(
    ("block", "name"),
    [
        pytest.param(
            {"resolved": {"shape": {"label": "gross disbursements (health)"}}},
            "gross disbursements (health)",
            id="measure",
        ),
        pytest.param(
            {"resolved": {"facets": {"provenance": {"label": "OECD DAC1"}}}},
            "OECD DAC1",
            id="dataset-title",
        ),
    ],
)
def test_a_part_with_no_words_of_its_own_is_named_by_what_it_counts_never_its_spec_id(
    repinned: bool, block: dict[str, Any], name: str
) -> None:
    """A reading with no question text and no sentence, as Search answered it or
    compiled again from a choice, is named by what its block measures, else by its
    dataset's title, in the "Counted as" line and every sentence naming it."""
    part = {**_scoped_part(), "variable": None}
    if repinned:
        part["scope"]["entries"][0]["origin"] = {"kind": "choice", "choice_id": "c"}
    reading = SearchReading.from_part(part)
    assert (reading.text, reading.sentence) == (None, None)

    named = part_name(reading, block)

    assert named == name
    assert str(reading.spec_id) not in named


def test_each_scope_choice_renders_one_line_that_sheds_its_label_with_the_detail() -> None:
    reading = SearchReading.from_part(_scoped_part())
    head = f'"health aid" definite {reading.spec_id}'

    whole = render_readings([reading], budget=10_000).text
    shed = render_readings([reading, reading], budget=600).text

    assert whole.splitlines()[2:] == [
        "   scope sector: sector:120 health, CRS 120 alone (explicit; 1 of 1 other options "
        "available)",
        "   scope region: region:members_only Africa's countries only (carried; 1 of 1 other "
        "options available)",
        "   scope measure_basis: measure_basis:gross gross disbursements (default; 1 of 2 other "
        "options available)",
    ]
    # The oldest reading folds to its head; the other keeps one line per choice, unlabelled.
    assert shed.splitlines()[1:] == [
        f"1. {head}",
        f"2. {head}",
        "   scope sector: sector:120 (explicit; 1 of 1 other options available)",
        "   scope region: region:members_only (carried; 1 of 1 other options available)",
        "   scope measure_basis: measure_basis:gross (default; 1 of 2 other options available)",
    ]


# Reader labels, as dfo-apis writes them, for US health aid to Africa: health as
# CRS 120 and 130, Africa with its regional buckets, gross disbursements.
_EXAMPLE_LABELS = {
    "sector:120+130": "health (CRS 120) and population and reproductive health (CRS 130)",
    "sector:120": "health (CRS 120)",
    "region:members_and_residuals": "Africa incl. regional buckets",
    "region:members_only": "Africa's countries only",
    "measure_basis:gross": "gross disbursements, current USD",
    "measure_basis:net": "net disbursements",
    "measure_basis:grant_equivalent": "grant equivalents",
}
_EXAMPLE_LINE = (
    "Counted as: health (CRS 120) and population and reproductive health (CRS 130) · "
    "Africa incl. regional buckets · gross disbursements, current USD."
)


def _example_part(variable: str = "health aid", **active: str) -> dict[str, Any]:
    """`_scoped_part` settled by declared defaults alone: health as CRS 120
    and 130, Africa with its regional buckets, gross disbursements, each
    option labelled as `_EXAMPLE_LABELS` says. `active` replaces an axis's
    active option."""
    part = _scoped_part()
    scope = part["scope"]
    defaults = {
        "sector": "sector:120+130",
        "region": "region:members_and_residuals",
        "measure_basis": "measure_basis:gross",
    }
    for choice in scope["choices"]:
        choice["provenance"] = "default"
        choice["active"] = active.get(choice["axis"], defaults[choice["axis"]])
        for option in choice["options"]:
            option["label"] = _EXAMPLE_LABELS[option["option_id"]]
    scope["entries"] = []
    return {**part, "variable": variable, "spec_id": scope["base"]["spec_id"]}


def _switchable_scope() -> dict[str, Any]:
    """The scope choices of `_scoped_part` (health as CRS 120 alone, the
    user's words; Africa's countries only, carried; gross disbursements by
    default, net out of reach beside CRS 120 alone), every option labelled as
    `_EXAMPLE_LABELS` says."""
    scope = _scoped_part()["scope"]
    for choice in scope["choices"]:
        for option in choice["options"]:
            option["label"] = _EXAMPLE_LABELS[option["option_id"]]
    return scope


def _manifest(identity: dict[str, Any], *, spec_id: str = "spec_served") -> dict[str, Any]:
    """A `get_data` manifest minted for `identity`, covering 2015 to 2024."""
    return {
        "definition": {"schema_version": 1, "spec_id": spec_id, "identity": identity},
        "coverage": {
            "rows": 30,
            "dimensions": [],
            "window": {"start_year": 2015, "end_year": 2024},
        },
    }


def _served_identity(
    *,
    residuals: bool = True,
    places: list[str] | None = None,
    netting: str | None = "Gross",
    **shape: str,
):
    """The example part's identity as a fetch served it: with or without the
    regional bucket, narrowed to `places` when given, on `netting`, and
    `shape` over its measure."""
    identity = copy.deepcopy(_example_part()["scope"]["base"]["identity"])
    if not residuals:
        identity["entities"]["destination"] = ["country/GHA", "country/KEN"]
    if places is not None:
        identity["entities"]["destination"] = places
    identity["slots"] = [s for s in identity["slots"] if s["property"] != "nettingBasis"]
    if netting is not None:
        identity["slots"].append(
            {"property": "nettingBasis", "binding": {"state": "value", "ref": netting}}
        )
    identity["shape"] |= shape
    return identity


def _fetched(part: dict[str, Any], identity: dict[str, Any] | None = None) -> dict[str, Any]:
    """`part`'s reading after a fetch returned data, served as `identity` when given."""
    reading = SearchReading.from_part(part).with_fetch(
        {"summary": "30 observations"},
        served=served_facts(_manifest(identity)) if identity is not None else None,
    )
    return reading.model_dump(mode="json")


def test_a_fetch_keeps_how_its_figures_were_served_on_a_reading_with_scope_choices() -> None:
    facts = served_facts(_manifest(_served_identity()))
    assert facts is not None
    scoped = SearchReading.from_part(_example_part()).with_fetch({"summary": "30"}, served=facts)
    unscoped = SearchReading.from_part({**_example_part(), "scope": None}).with_fetch(
        {"summary": "30"}, served=facts
    )

    assert scoped.fetch is not None
    assert scoped.fetch.served == ServedScope(
        spec_id="spec_served",
        roles=(
            ServedRole(role="origin", members=1),
            ServedRole(role="destination", members=2, residuals=("DACAfricaUnallocated",)),
        ),
        measured_property="amount",
        netting_basis="Gross",
        components=(ServedComponent(role="whole", periods=((2015, 2024),)),),
    )
    assert SearchReading.model_validate_json(scoped.model_dump_json()) == scoped
    assert unscoped.model_dump(mode="json")["fetch"] == {"summary": "30", "refusal_code": None}
    assert served_facts({"coverage": {}}) is None


@pytest.mark.parametrize(
    ("identity", "line"),
    [
        pytest.param(None, _EXAMPLE_LINE, id="no-served-record"),
        pytest.param(_served_identity(), _EXAMPLE_LINE, id="served-as-chosen"),
        pytest.param(
            _served_identity(residuals=False),
            "Counted as: health (CRS 120) and population and reproductive health (CRS 130) · "
            "Africa's countries only · "
            "gross disbursements, current USD.",
            id="buckets-dropped",
        ),
        pytest.param(
            _served_identity(places=["country/GHA"]),
            "Counted as: health (CRS 120) and population and reproductive health (CRS 130) · "
            "gross disbursements, current USD.",
            id="fetched-one-country-of-the-region",
        ),
        pytest.param(
            _served_identity(netting="Net"),
            "Counted as: health (CRS 120) and population and reproductive health (CRS 130) · "
            "Africa incl. regional buckets · net disbursements.",
            id="served-net",
        ),
        pytest.param(
            _served_identity(netting=None, measured_property="commitment"),
            "Counted as: health (CRS 120) and population and reproductive health (CRS 130) · "
            "Africa incl. regional buckets · "
            "gross disbursements, current USD (the figures served differ from this choice).",
            id="served-on-no-listed-basis",
        ),
    ],
)
def test_the_basis_line_states_each_choice_as_the_figures_were_served(
    identity: dict[str, Any] | None, line: str
) -> None:
    assert basis_line([_fetched(_example_part(), identity)], specs={}, plans=[]) == line


def test_the_basis_line_states_each_label_as_search_wrote_it() -> None:
    """The line holds no copy of its own for an option: a label search wrote
    as the option id is stated as written."""
    part = _scoped_part()
    for choice in part["scope"]["choices"]:
        for option in choice["options"]:
            option["label"] = option["option_id"]

    assert basis_line([_fetched(part)], specs={}, plans=[]) == (
        "Counted as: sector:120 · region:members_only · measure_basis:gross."
    )


def test_a_plan_steps_served_record_leaves_the_planners_ledger_text_as_it_was() -> None:
    """A reading a plan step retrieved keeps its served record for the basis
    line, and the planner reads it as no fetch reached it."""
    searched = SearchReading.from_part(_example_part())
    retrieved = searched.with_served(served_facts(_manifest(_served_identity(residuals=False))))
    planned = {"sources": [{"spec_id": searched.spec_id}]}

    assert retrieved.fetch is not None and retrieved.fetch.served is not None
    for budget in (10_000, 200):
        assert (
            render_readings([retrieved], budget=budget).text
            == render_readings([searched], budget=budget).text
        )
    assert SearchReading.model_validate_json(retrieved.model_dump_json()) == retrieved
    assert "Africa's countries only" in (
        basis_line([retrieved.model_dump(mode="json")], specs={}, plans=[planned]) or ""
    )


@pytest.mark.parametrize(
    "offers",
    [
        pytest.param({}, id="no-offers"),
        pytest.param(
            {"alternatives": [{"spec_id": "spec_net", "label": "net disbursements"}]},
            id="other-counts",
        ),
        pytest.param(
            {"other_prices": [{"spec_id": "spec_constant", "label": "constant prices"}]},
            id="other-prices-only",
        ),
    ],
)
def test_the_basis_line_states_the_count_search_elected_once(offers: dict[str, Any]) -> None:
    """A part whose count search elected states it, whatever else it offers,
    and a part whose scope holds a count basis states that clause alone."""
    elected = {"counted_as": "gross disbursements", **offers}
    unscoped = _fetched({**_example_part(), "scope": None, **elected})
    scoped = _fetched({**_example_part(), **elected})

    assert basis_line([unscoped], specs={}, plans=[]) == "Counted as: gross disbursements."
    assert basis_line([scoped], specs={}, plans=[]) == _EXAMPLE_LINE


def test_the_basis_line_is_none_for_parts_unused_refused_or_without_a_basis() -> None:
    searched = SearchReading.from_part(_example_part()).model_dump(mode="json")
    refused = SearchReading.from_part(_example_part()).with_fetch({"code": "over_ceiling"})
    unscoped = _fetched({**_example_part(), "scope": None})
    planned = {"sources": [{"spec_id": _example_part()["spec_id"]}]}

    assert (
        basis_line([searched, refused.model_dump(mode="json"), unscoped], specs={}, plans=[])
        is None
    )
    assert basis_line([searched], specs={}, plans=[planned]) == _EXAMPLE_LINE


def test_a_fetched_two_choice_reading_offers_a_chip_per_option_search_can_serve() -> None:
    """Health as CRS 120 alone and gross disbursements give one chip each for
    CRS 120 and 130 and grant equivalents; net, out of reach beside CRS 120
    alone, gives none. A reading the turn did not fetch, or a plan step
    retrieved, offers no chip."""
    scope = _switchable_scope()
    scope["choices"] = [c for c in scope["choices"] if c["axis"] != "region"]
    part = {**_scoped_part(), "scope": scope}
    searched = SearchReading.from_part(part)
    facts = served_facts(_manifest(_served_identity()))
    assert facts is not None
    planned = searched.with_served(facts)

    chips = scope_chips([_fetched(part)], specs={})

    assert chips == [
        ScopeChip(
            label="health (CRS 120) and population and reproductive health (CRS 130)",
            choice_id=f"{scope['id']}:sector",
            option_id="sector:120+130",
            spec_id=searched.spec_id,
        ),
        ScopeChip(
            label="grant equivalents",
            choice_id=f"{scope['id']}:measure_basis",
            option_id="measure_basis:grant_equivalent",
            spec_id=searched.spec_id,
        ),
    ]
    assert scope_chips([searched.model_dump(mode="json")], specs={}) == []
    assert scope_chips([planned.model_dump(mode="json")], specs={}) == []


_TWO_YEARS = {"kind": "range", "start_year": 2015, "end_year": 2020}


@pytest.mark.parametrize(
    ("scopes", "region_chip"),
    [
        ([{"window": _TWO_YEARS}], True),
        ([{"entities": {"destination": ["Ghana", "Kenya"]}}], False),
        ([{"window": _TWO_YEARS}, {"entities": {"destination": ["Ghana"]}}], False),
    ],
    ids=["period-only", "places-named", "places-named-by-a-later-fetch"],
)
def test_a_fetch_that_named_its_places_offers_no_region_chip(
    scopes: list[dict[str, Any]], region_chip: bool
) -> None:
    """The chip refetches with each of the answer's fetches, and places one of
    them names replace the region's members, so a region option would change
    nothing; the other choices still offer theirs. No served record is needed
    to tell."""
    reading = SearchReading.from_part(_scoped_part())
    for scope in scopes:
        reading = reading.with_fetch({"summary": "30 observations"}, args={"scope": scope})

    options = [chip.option_id for chip in scope_chips([reading.model_dump(mode="json")], specs={})]

    assert reading.fetch is not None
    assert [args["scope"] for args in reading.fetch.args] == scopes
    assert ("region:members_and_residuals" in options) is region_chip
    assert "sector:120+130" in options


def _education_part() -> dict[str, Any]:
    """`_scoped_part` asked for as education aid, under its own spec_id and base, so its
    choices are its own."""
    part = {**_scoped_part(), "variable": "education aid", "spec_id": "spec_edu"}
    scope = part["scope"]
    scope["id"] = scope["base"]["spec_id"] = "spec_edu_base"
    for choice in scope["choices"]:
        choice["id"] = f"spec_edu_base:{choice['axis']}"
    return part


def test_chips_run_by_axis_name_their_part_when_several_offer_them_and_stop_at_four() -> None:
    health = _fetched(_scoped_part())
    education = _fetched(_education_part())

    chips = scope_chips([health, education], specs={})

    assert [(chip.label.split(":")[0], chip.option_id, chip.spec_id) for chip in chips] == [
        ('"health aid"', "sector:120+130", health["spec_id"]),
        ('"education aid"', "sector:120+130", "spec_edu"),
        ('"health aid"', "region:members_and_residuals", health["spec_id"]),
        ('"education aid"', "region:members_and_residuals", "spec_edu"),
    ]


def test_a_choice_offers_chips_only_on_its_newest_reading() -> None:
    """A switch compiled a newer reading of the same choices, and both were
    fetched. A chip on the older reading would be refused as stale
    (`stored_choice`), so only the newer reading offers chips, each named as
    the only part offering them."""
    older = _fetched(_scoped_part())
    newer = _fetched({**_scoped_part(), "spec_id": "spec_switched"})

    assert scope_chips([older, newer], specs={}) == scope_chips([newer], specs={})


def test_chips_name_their_part_only_when_the_chips_offered_span_several_parts() -> None:
    """Health offers four chips before education's measure-basis chip, which
    the cut to four leaves out, so the chips offered name no part."""
    health = _scoped_part()
    sector = next(c for c in health["scope"]["choices"] if c["axis"] == "sector")
    sector["options"].append(
        {**sector["options"][0], "option_id": "sector:121", "label": "CRS 121"}
    )
    education = _education_part()
    education["scope"]["choices"] = [
        c for c in education["scope"]["choices"] if c["axis"] == "measure_basis"
    ]

    chips = scope_chips([_fetched(health), _fetched(education)], specs={})

    assert {chip.spec_id for chip in chips} == {health["spec_id"]}
    assert [chip.label for chip in chips][1] == "CRS 121"


@pytest.mark.parametrize(
    ("active", "kept"),
    [("sector:120+130", True), ("sector:120", False)],
    ids=["kept", "switched-back"],
)
def test_the_turn_after_a_chip_reverses_it_only_by_moving_its_choice_back(
    active: str, kept: bool
) -> None:
    """A chip moved health from CRS 120 alone to CRS 120 and 130. The next turn
    reverses it when its newest reading of that choice is back on CRS 120,
    and keeps it otherwise, a turn that read no part with the choice included."""
    part = _scoped_part()
    scope = part["scope"]
    scope["choices"][0]["active"] = active
    applied = {
        "choice_id": f"{scope['id']}:sector",
        "option_id": "sector:120+130",
        "from_option_id": "sector:120",
    }

    assert chip_kept(applied, [SearchReading.from_part(part).model_dump(mode="json")]) is kept
    assert chip_kept(applied, []) is True


_NET = {"spec_id": "spec_net", "label": "net disbursements"}


def _counted_part() -> dict[str, Any]:
    """`_scoped_part` counted as gross disbursements, offering net disbursements as another count."""
    return {**_scoped_part(), "counted_as": "gross disbursements", "alternatives": [_NET]}


def _net_reading(offering: dict[str, Any]) -> dict[str, Any]:
    """The reading a fetch of `_NET` gains, read as the other count `offering` offers."""
    reading = SearchReading.from_part(
        {"variable": "health aid", "status": "chosen", "spec_id": _NET["spec_id"]}
    ).model_copy(
        update={
            "sibling_of": SiblingReading(
                spec_id=offering["spec_id"], axis="what", label=_NET["label"]
            ),
            "counted_as": _NET["label"],
        }
    )
    return reading.with_fetch({"summary": "30 observations"}).model_dump(mode="json")


def test_a_part_offering_another_count_offers_its_count_chip_first() -> None:
    """The count chip runs before every scope chip, and the cut to four keeps
    it. Once the part reads the other count, its offering reading offers no
    count chip and the choice is on the other count."""
    gross = _fetched(_counted_part())
    choice_id = f"{gross['spec_id']}:count"

    chips = scope_chips([gross], specs={})
    switched = [gross, _net_reading(gross)]

    assert chips[0] == ScopeChip(
        label="net disbursements",
        choice_id=choice_id,
        option_id="spec_net",
        spec_id=gross["spec_id"],
    )
    assert len(chips) == 4
    assert [chip.choice_id for chip in scope_chips(switched, specs={})].count(choice_id) == 0
    assert stored_count(switched, choice_id) == (
        SearchReading.model_validate(gross),
        "spec_net",
    )
    assert stored_count(switched, f"{gross['spec_id']}:sector") is None


@pytest.mark.parametrize(("net", "kept"), [(True, True), (False, False)], ids=["kept", "back"])
def test_the_turn_after_a_count_chip_reverses_it_only_by_reading_the_count_it_left(
    net: bool, kept: bool
) -> None:
    """A count chip moved health aid from gross to net disbursements. The next
    turn reverses it when its newest reading of the choice reads gross again,
    and keeps it when it reads net or names no reading of the choice."""
    gross = _fetched(_counted_part())
    applied = {
        "choice_id": f"{gross['spec_id']}:count",
        "option_id": "spec_net",
        "from_option_id": gross["spec_id"],
    }
    readings = [gross, _net_reading(gross)] if net else [gross]

    assert chip_kept(applied, readings) is kept
    assert chip_kept(applied, []) is True


def test_a_plan_reading_a_windowed_copy_uses_the_reading_it_was_copied_from() -> None:
    """A search over 2024 found the part, and the plan reads 2015 to 2024
    from a windowed copy of it: the copy's source names the reading it was
    copied from, so the basis line speaks for that reading."""
    plan = _plan("guatemala_top_donors")
    (copy_id,) = (source.spec_id for source in PlanRecord.from_plan(plan).sources)
    searched = SearchReading.from_part(_example_part()).model_dump(mode="json")
    origin = _example_part()["spec_id"]

    windowed = PlanRecord.from_plan(plan, windowed_from={copy_id: origin})
    unmapped = PlanRecord.from_plan(plan)

    assert [source.windowed_from for source in windowed.sources] == [origin]
    assert "windowed_from" not in unmapped.model_dump(mode="json")["sources"][0]
    assert (
        basis_line([searched], specs={}, plans=[windowed.model_dump(mode="json")]) == _EXAMPLE_LINE
    )
    assert basis_line([searched], specs={}, plans=[unmapped.model_dump(mode="json")]) is None


_HEALTH_ALL = "health (CRS 120) and population and reproductive health (CRS 130)"


def _named_part(variable: str, **active: str) -> dict[str, Any]:
    """`_example_part` under its own spec_id, named `variable`."""
    return {**_example_part(variable, **active), "spec_id": f"spec_{variable}"}


@pytest.mark.parametrize(
    ("others", "line"),
    [
        pytest.param([{}], _EXAMPLE_LINE, id="alike"),
        pytest.param(
            [{"sector": "sector:120"}],
            "Counted as: Africa incl. regional buckets · gross disbursements, current USD; "
            f'"health aid": {_HEALTH_ALL}; "health aid to Ghana": health (CRS 120).',
            id="shared-clauses-once",
        ),
        pytest.param(
            [{"sector": "sector:120"}, {"sector": "sector:120"}],
            "Counted as: Africa incl. regional buckets · gross disbursements, current USD; "
            f'"health aid": {_HEALTH_ALL}; '
            '"health aid to Ghana" and "health aid to Kenya": health (CRS 120).',
            id="same-remainder-shares-names",
        ),
        pytest.param(
            [
                {
                    "sector": "sector:120",
                    "region": "region:members_only",
                    "measure_basis": "measure_basis:net",
                }
            ],
            f'Counted as: "health aid": {_HEALTH_ALL} · Africa incl. regional buckets · '
            'gross disbursements, current USD; "health aid to Ghana": health (CRS 120) · '
            "Africa's countries only · net disbursements.",
            id="no-shared-clause",
        ),
    ],
)
def test_parts_state_the_clauses_they_share_once_and_each_names_its_own(
    others: list[dict[str, str]], line: str
) -> None:
    """Health aid beside aid to Ghana, then Kenya, each counted on `others`."""
    places = ("health aid to Ghana", "health aid to Kenya")
    readings = [_fetched(_example_part())] + [
        _fetched(_named_part(place, **active))
        for place, active in zip(places, others, strict=False)
    ]

    assert basis_line(readings, specs={}, plans=[]) == line


def _composite_manifest(identity: dict[str, Any], **periods: list[list[int]]) -> dict[str, Any]:
    """`_manifest` of a composite frame whose `trace.components` serve each role over its
    `periods`, shaped as dfo-apis' `materialise.composite.ComponentSummary` writes them."""
    return _manifest(identity) | {
        "trace": {
            "components": [
                {"role": role, "periods": spans, "dropped_years": [], "rows": 10, "zero_rows": 0}
                for role, spans in periods.items()
            ]
        }
    }


def test_a_fetch_keeps_the_components_of_a_composite_frame() -> None:
    # Minted by dfo-apis' `tests/datasets_api/test_mint_composite.py` client.
    manifest = json.loads(
        (
            Path(__file__).parents[4]
            / "data-mcp/tests/fixtures/mint_composite_kenya_education.json"
        ).read_text()
    )

    facts = served_facts(manifest)

    assert facts is not None
    assert facts["components"] == [
        {"role": "bilateral", "periods": [[2020, 2021]]},
        {"role": "imputed", "periods": [[2020, 2021]]},
    ]


_INCLUSIVE = {
    "id": "spec_choice:provider",
    "axis": "provider",
    "rule": "provider_scope",
    "provenance": "explicit",
    "active": "provider:inclusive",
    "options": [
        {
            "option_id": "provider:bilateral",
            "label": "bilateral aid only",
            "binding": {"kind": "provider", "scope": "bilateral"},
            "availability": {"status": "available"},
        },
        {
            "option_id": "provider:inclusive",
            "label": "including imputed multilateral aid",
            "binding": {"kind": "provider", "scope": "inclusive"},
            "availability": {
                "status": "partial",
                "years": [[2011, 2024]],
                "code": "imputed_coverage",
            },
        },
    ],
}


@pytest.mark.parametrize(
    ("choices", "manifest", "line"),
    [
        pytest.param(
            [],
            _composite_manifest(
                _served_identity(), bilateral=[[2011, 2024]], imputed=[[2011, 2024]]
            ),
            _EXAMPLE_LINE.removesuffix(".")
            + " · bilateral plus imputed multilateral, 2011 to 2024.",
            id="stacked",
        ),
        pytest.param(
            [_INCLUSIVE],
            _composite_manifest(
                _served_identity(), bilateral=[[2011, 2024]], imputed=[[2011, 2024]]
            ),
            _EXAMPLE_LINE.removesuffix(".")
            + " · bilateral plus imputed multilateral, 2011 to 2024.",
            id="stacked-as-the-provider-choice",
        ),
        pytest.param(
            [],
            _composite_manifest(
                _served_identity(netting="Net"),
                headline_net=[[2015, 2017]],
                headline_ge=[[2018, 2024]],
            ),
            "Counted as: health (CRS 120) and population and reproductive health (CRS 130) · "
            "Africa incl. regional buckets · net to 2017, grant equivalents from 2018.",
            id="headline",
        ),
        pytest.param(
            [],
            _composite_manifest(
                _served_identity(), bilateral=[[2011, 2024]], regional_share=[[2011, 2024]]
            ),
            _EXAMPLE_LINE,
            id="a-role-this-release-does-not-read",
        ),
    ],
)
def test_the_basis_line_states_a_composite_frame_from_its_served_components(
    choices: list[dict[str, Any]], manifest: dict[str, Any], line: str
) -> None:
    part = _example_part()
    part["scope"]["choices"].extend(copy.deepcopy(choices))
    reading = SearchReading.from_part(part).with_fetch(
        {"summary": "30 observations"}, served=served_facts(manifest)
    )

    assert basis_line([reading.model_dump(mode="json")], specs={}, plans=[]) == line


@pytest.mark.parametrize(
    ("published", "clause"),
    [
        (None, "bilateral aid only"),
        ("contributions", f"including imputed multilateral aid ({SERVED_OTHERWISE})"),
        ("multilateral", f"including imputed multilateral aid ({SERVED_OTHERWISE})"),
    ],
    ids=[
        "bilateral-the-only-other",
        "a-contributions-total-offered-too",
        "a-multilateral-total-offered-too",
    ],
)
def test_figures_with_no_imputed_component_name_bilateral_only_when_nothing_else_fits(
    published: str | None, clause: str
) -> None:
    """An inclusive choice served with no imputed component: the figures are
    bilateral flows alone or a published total counting core contributions to
    multilaterals, with or without bilateral flows, which the record does not
    tell apart. With only a bilateral option besides, they read as it; with
    such a total's option offered too, the choice says the figures differ
    from it."""
    choice = copy.deepcopy(_INCLUSIVE)
    if published is not None:
        choice["options"].append(
            {
                "option_id": f"provider:{published}",
                "label": "core contributions to multilaterals",
                "binding": {"kind": "provider", "scope": published},
                "availability": {"status": "available"},
            }
        )
    part = _example_part()
    part["scope"]["choices"].append(choice)
    reading = SearchReading.from_part(part).with_fetch(
        {"summary": "30 observations"}, served=served_facts(_manifest(_served_identity()))
    )

    line = basis_line([reading.model_dump(mode="json")], specs={}, plans=[])

    assert line == _EXAMPLE_LINE.removesuffix(".") + f" \u00b7 {clause}."


def _total_block(spec_id: str, netting: str) -> dict[str, Any]:
    """The spec block Search returns for US ODA counted on `netting`, with
    the labels it names the measure and the concept by, as dfo-apis writes it."""
    label = f"{netting.lower()} disbursements (official development assistance)"
    return {
        "spec_id": spec_id,
        "resolved": {
            "measure_label": f"{netting.lower()} disbursements",
            "shape": {"label": label},
            "concept_label": "official development assistance",
        },
    }


@pytest.mark.parametrize(
    ("switched", "total_name"),
    [
        pytest.param(True, "official development assistance", id="switched-to-net"),
        pytest.param(False, '"ODA gross disbursements"', id="unswitched"),
    ],
)
def test_a_part_compiled_from_its_choice_is_named_by_searchs_label_for_what_it_serves(
    switched: bool, total_name: str
) -> None:
    """A share of US aid to health: a switch of the total's basis to net
    re-pins it, and the reading keeps the words written for the gross pin.
    Search's label for the net pin names it instead. An unswitched total
    keeps its words."""
    total = _example_part("ODA gross disbursements", measure_basis="measure_basis:gross")
    total["spec_id"] = "spec_total"
    if switched:
        basis = next(c for c in total["scope"]["choices"] if c["axis"] == "measure_basis")
        basis["active"] = "measure_basis:net"
        total["scope"]["entries"] = [
            {
                "axis": "measure_basis",
                "option_id": "measure_basis:net",
                "provenance": "explicit",
                "origin": {"kind": "choice", "choice_id": basis["id"]},
            }
        ]
    specs = {"spec_total": _total_block("spec_total", "Net" if switched else "Gross")}
    readings = [_fetched(_example_part(sector="sector:120")), _fetched(total)]

    basis = "net disbursements" if switched else "gross disbursements, current USD"
    shared = "Africa incl. regional buckets" + ("" if switched else f" · {basis}")
    health_own = " · gross disbursements, current USD" if switched else ""
    total_own = f" · {basis}" if switched else ""
    assert basis_line(readings, specs=specs, plans=[]) == (
        f'Counted as: {shared}; "health aid": health (CRS 120){health_own}; '
        f"{total_name}: {_HEALTH_ALL}{total_own}."
    )


_BEFORE_CONCEPTS = {
    "measure_label": "gross disbursements",
    "shape": {"label": "gross disbursements (official development assistance)"},
}


def _health_share_basis_line(resolved: dict[str, object], *, total_region: bool = False) -> str:
    """The basis line of a share of health aid in all official development
    assistance, whose total was compiled again from its basis choice and so
    is named by Search's names for its block, `resolved`. With `total_region`
    the total keeps its region choice, a clause of its own that names it."""
    health = _example_part(sector="sector:120+130")
    scope = health["scope"]
    scope["choices"] = [c for c in scope["choices"] if c["axis"] != "region"]
    sector = next(c for c in scope["choices"] if c["axis"] == "sector")
    next(o for o in sector["options"] if o["option_id"] == "sector:120+130")["label"] = (
        "health incl. population and reproductive health (CRS 120 + 130)"
    )
    bilateral = copy.deepcopy(_INCLUSIVE)
    bilateral["active"] = "provider:bilateral"
    bilateral["options"][0]["label"] = "bilateral flows only"
    scope["choices"].append(bilateral)

    total = _example_part("ODA gross disbursements")
    total["spec_id"] = "spec_total"
    total_scope = total["scope"]
    kept = ("measure_basis", "region") if total_region else ("measure_basis",)
    total_scope["choices"] = [c for c in total_scope["choices"] if c["axis"] in kept]
    basis = next(c for c in total_scope["choices"] if c["axis"] == "measure_basis")
    total_scope["entries"] = [
        {
            "axis": "measure_basis",
            "option_id": "measure_basis:gross",
            "provenance": "explicit",
            "origin": {"kind": "choice", "choice_id": basis["id"]},
        }
    ]
    specs = {"spec_total": {"spec_id": "spec_total", "resolved": resolved}}
    return basis_line([_fetched(health), _fetched(total)], specs=specs, plans=[])


_HEALTH_CLAUSES = (
    "Counted as: gross disbursements, current USD; "
    '"health aid": health incl. population and reproductive health '
    "(CRS 120 + 130) \u00b7 bilateral flows only"
)


@pytest.mark.parametrize(
    "resolved",
    [
        pytest.param(
            {**_BEFORE_CONCEPTS, "concept_label": "official development assistance"},
            id="concept",
        ),
        pytest.param(_BEFORE_CONCEPTS, id="no-concept"),
    ],
)
def test_the_basis_line_reads_each_clause_once_and_leaves_out_a_part_with_none_of_its_own(
    resolved: dict[str, object],
) -> None:
    """A share of health aid in all official development assistance, the
    total counted on the basis health aid shares. The basis reads once, and
    the total, left with no clause of its own, goes unnamed."""
    assert _health_share_basis_line(resolved) == f"{_HEALTH_CLAUSES}."


def test_the_basis_line_names_a_total_by_its_concept() -> None:
    """The same share, the total also counted on a region. The total was
    compiled again from its basis choice, so Search's names for its block
    name it: its `concept_label`, which states no measure, since its measure is
    one of the shared clauses."""
    resolved = {**_BEFORE_CONCEPTS, "concept_label": "official development assistance"}

    assert _health_share_basis_line(resolved, total_region=True) == (
        f"{_HEALTH_CLAUSES}; official development assistance: Africa incl. regional buckets."
    )


def test_a_total_from_a_search_stating_no_concept_is_named_by_searchs_label_as_written() -> None:
    """The same share from a Search that sends no `concept_label`: the total is
    named by its shape label as Search composed it, measure included, so the
    measure reads in the name and again in the shared clauses."""
    assert _health_share_basis_line(_BEFORE_CONCEPTS, total_region=True) == (
        f"{_HEALTH_CLAUSES}; gross disbursements (official development assistance): "
        "Africa incl. regional buckets."
    )


@pytest.mark.parametrize(
    ("provenance", "code", "why"),
    [
        ("carried", None, "an earlier choice did not apply here"),
        ("explicit", "stated_choice_not_applied", "the option you asked for is not available here"),
    ],
    ids=["carried", "stated"],
)
def test_a_partial_option_and_a_dropped_entry_say_why(
    provenance: str, code: str | None, why: str
) -> None:
    part = _example_part()
    scope = part["scope"]
    basis = next(choice for choice in scope["choices"] if choice["axis"] == "measure_basis")
    basis["options"][0]["availability"] = {
        "status": "partial",
        "years": [[2011, 2024]],
        "code": "imputed_coverage",
        "detail": {},
    }
    origin = (
        {"kind": "choice", "choice_id": "earlier:region"}
        if provenance == "carried"
        else {"kind": "text", "text": "African countries", "start": 0, "end": 17}
    )
    dropped = {
        "entry": {
            "axis": "region",
            "option_id": "region:members_only",
            "provenance": provenance,
            "origin": origin,
        },
        "cause": "no_summed_region",
    }
    scope["dropped_entries"] = [dropped if code is None else {**dropped, "code": code}]

    assert basis_line([_fetched(part)], specs={}, plans=[]) == (
        "Counted as: health (CRS 120) and population and reproductive health (CRS 130) · "
        "Africa incl. regional buckets · gross disbursements, current USD (imputed "
        f"multilateral aid covers only some years: 2011-2024) · {why}: Africa's countries only."
    )


@pytest.mark.parametrize("from_this_turn", [True, False], ids=["turn-own-search", "user-choice"])
def test_a_carried_entry_that_changed_nothing_adds_no_clause_unless_the_user_made_it(
    from_this_turn: bool,
) -> None:
    # A second search of a turn carries the first search's choices in. Search drops a
    # carried entry for an axis the part has no choice on (`axis_absent`) and one whose
    # option the part already holds (`entry_on_axis`); neither changed the figures, so
    # the line says nothing of them when the turn's own search carried them. An entry
    # carried from an earlier turn's choice is the user's, and its clause stays.
    part = _example_part()
    own = f"{part['scope']['id']}:region"

    def carried(axis: str, option_id: str, cause: str) -> dict[str, Any]:
        return {
            "entry": {
                "axis": axis,
                "option_id": option_id,
                "provenance": "carried",
                "origin": {
                    "kind": "choice",
                    "choice_id": own if from_this_turn else "earlier_turn:region",
                },
            },
            "code": "carried_choice_not_applied",
            "cause": cause,
        }

    part["scope"]["dropped_entries"] = [
        carried("provider", "provider:inclusive", "axis_absent"),
        carried("region", "region:members_and_residuals", "entry_on_axis"),
    ]

    line = basis_line([_fetched(part)], specs={}, plans=[])

    clause = REASON_COPY["carried_choice_not_applied"]
    if from_this_turn:
        assert line == _EXAMPLE_LINE
    else:
        assert clause in line


def _filtered_top_donors(role: str, *, names: list[str] | None = None) -> dict[str, Any]:
    """The recorded top donors to Guatemala, with a filter between the
    retrieval and the rank keeping countries on `role`, or, given `names`,
    the entities of `role` the retrieval names in their place, ranked among
    those named, as its plan record's JSON."""
    raw = copy.deepcopy(_FIXTURE["plans"]["guatemala_top_donors"])
    among = "population" if names is None else "named"
    for decision in raw["decisions"]:
        if decision["slot"] == "ranking_scope":
            decision["fixes"]["among"] = among
    countries = [
        {"kind": "place_level", "level": "Country", "role": role, "strict": True}
        if names is None
        else {"kind": "entity_in", "names": names, "role": role}
    ]
    dataset, rank = raw["evidence_requirements"]
    named = [{"name": name, "role": role} for name in names or ()]
    raw["evidence_requirements"] = [
        {
            **dataset,
            "entities": [*dataset["entities"], *named],
            "across": [word for word in dataset["across"] if not named or word != role],
        },
        {
            "kind": "filter",
            "id": "kept",
            "decision_ids": ["ranking_scope"],
            "input_id": dataset["id"],
            "predicates": countries,
        },
        {**rank, "input_id": "kept", "among": among},
    ]
    retrieve, ranked = raw["translation"]["operations"]
    raw["translation"]["operations"] = [
        retrieve,
        {
            "kind": "filter",
            "id": "kept",
            "requirement_id": "kept",
            "input": retrieve["id"],
            "predicates": countries,
        },
        {**ranked, "input": "kept", "among": among},
    ]
    fetch, top = raw["workflow"]["steps"]
    raw["workflow"]["steps"] = [
        fetch,
        {
            **fetch,
            "id": "kept",
            "operation_id": "kept",
            "tool": {"server": "analysis-mcp", "name": "filter"},
            "args": {},
            "bindings": {"frame_ref": {"from_step": fetch["id"], "output": "frame_ref"}},
        },
        {**top, "bindings": {"frame_ref": {"from_step": "kept", "output": "frame_ref"}}},
    ]
    return PlanRecord.from_plan(Plan.model_validate(raw)).model_dump(mode="json")


@pytest.mark.parametrize(
    ("narrowed", "clause"),
    [
        ("donor", "bilateral: read as only donor countries"),
        ("recipient", "the option you asked for is not available here"),
        ("donor names", "the option you asked for is not available here"),
        (None, "the option you asked for is not available here"),
    ],
    ids=[
        "filter-on-the-axis-role",
        "filter-on-another-role",
        "names-on-the-axis-role",
        "no-filter",
    ],
)
def test_a_stated_entry_a_plan_filter_met_reads_as_the_filter(
    narrowed: str | None, clause: str
) -> None:
    # "now only bilateral aid" over a per-donor table: Search drops
    # `provider:bilateral`, which the table has no axis for, and the plan
    # keeps the donor countries by a filter. The line names that reading.
    # With no level kept on the donors, or only a list of donors named ("which
    # G7 donors gave the most bilateral aid"), which applies no class, the
    # entry still reads as not applied.
    part = _example_part()
    part["scope"]["dropped_entries"] = [
        {
            "entry": {
                "axis": "provider",
                "option_id": "provider:bilateral",
                "provenance": "explicit",
                "origin": {"kind": "text", "text": "now only bilateral aid", "start": 9, "end": 18},
            },
            "code": "stated_choice_not_applied",
            "cause": "axis_absent",
        }
    ]
    plans = []
    if narrowed is not None:
        record = (
            _filtered_top_donors("donor", names=["Canada", "France", "Germany", "Italy"])
            if narrowed == "donor names"
            else _filtered_top_donors(narrowed)
        )
        record["sources"][0]["spec_id"] = part["spec_id"]
        plans.append(record)

    assert basis_line([_fetched(part)], specs={}, plans=plans) == (
        f"{_EXAMPLE_LINE.removesuffix('.')} · {clause}."
    )


# Every reason code `resolved.scope_choices` names.
_CONTRACT_REASON_CODES = {
    "provider_not_offered",
    "imputed_coverage",
    "basis_not_published",
    "residuals_need_summed_region",
    "conflicts_with",
    "carried_choice_not_applied",
    "stated_choice_not_applied",
    "option_not_covered",
    "contributions_counted",
}


def test_every_reason_code_has_copy() -> None:
    assert set(REASON_COPY) == set(get_args(ScopeReasonCode)) == _CONTRACT_REASON_CODES
    assert all(REASON_COPY.values())


def test_a_reading_with_no_text_heads_its_line_with_its_status() -> None:
    """A seed's reading has no question text, so its head names no quoted text."""
    reading = SearchReading.from_part(
        {"status": "definite", "spec_id": "spec_a", "resolved": "Aid to Kenya"}, origin="seed"
    )

    lines = render_readings([reading], budget=10_000).text.splitlines()

    assert lines[1] == "1. definite spec_a (from seed)"


@pytest.mark.parametrize("name", ["kenya_sectors", "france_bilateral"])
@pytest.mark.parametrize("budget", range(100, 2400, 50))
def test_readings_render_fits_its_budget_repeats_and_lists_the_ids_it_names(
    name: str, budget: int
) -> None:
    readings = _readings(name)
    rendered = render_readings(readings, budget=budget)
    assert len(rendered.text) <= budget
    assert rendered == render_readings(readings, budget=budget)
    every_id = {
        spec_id
        for reading in readings
        for spec_id in (reading.spec_id, *(c.spec_id for c in reading.candidates))
        if spec_id
    }
    assert set(rendered.spec_ids) == {
        spec_id for spec_id in every_id if re.search(rf"{spec_id}\b", rendered.text)
    }


def test_readings_fold_the_oldest_first_and_keep_ids_and_blocking_codes() -> None:
    readings = _readings("kenya_sectors")
    text = render_readings(readings, budget=700).text

    lines = text.splitlines()
    assert lines[1] == (
        '1. "aid by sector" no_data; warnings: retrieval_score_weak, '
        "time_text_not_parsed, !role_text_not_recognised, skills_not_matchable"
    )
    assert lines[2].startswith(
        '2. "official development assistance by sector" definite '
        "spec_ab788eeca3bf5fc6bddb31cef15936e3; fetched;"
    )
    assert lines[-1].startswith("Skills named")


def test_readings_drop_the_oldest_with_a_count_when_folding_is_not_enough() -> None:
    text = render_readings(_readings("kenya_sectors"), budget=420).text

    lines = text.splitlines()
    assert lines[1] == "(2 earlier readings not shown)"
    assert lines[2].startswith('3. "aid by sector" definite spec_171f6e6af278db843fb67e29ec117d20')


@pytest.mark.parametrize(
    ("category", "line"),
    [
        (None, '1. "aid" no data: role_not_resolved'),
        ("unresolved", '1. "aid" no data: role_not_resolved (unresolved)'),
    ],
)
def test_a_no_data_reading_names_its_reason_and_category_in_place_of_its_status(
    category: str | None, line: str
) -> None:
    """A later turn can tell a part search could not read from one it read and
    found empty."""
    part = {"variable": "aid", "status": "no_data", "reason": "role_not_resolved"}
    if category is not None:
        part["category"] = category
    reading = SearchReading.from_part(part)

    text = render_readings([reading], budget=10_000).text

    assert reading.category == category
    assert SearchReading.model_validate(reading.model_dump()).category == category
    assert text.splitlines()[1] == line


def test_a_qualifier_refusal_keeps_its_rejected_phrases_and_unused_broader_match() -> None:
    reading = SearchReading.from_part(
        {
            "variable": "aid to Kenya for HIV",
            "status": "no_data",
            "reason": "qualifier_not_bound",
            "unbound_qualifiers": ["HIV", "AIDS", "HIV"],
            "flagged_match": "Gross ODA disbursements to Kenya for health.",
        }
    )

    assert reading.unbound_qualifiers == ("HIV", "AIDS")
    assert reading.flagged_match == "Gross ODA disbursements to Kenya for health."
    rendered = render_readings([reading], budget=10_000)
    assert "refused phrases: HIV, AIDS" in rendered.text
    assert "broader unused match: Gross ODA disbursements to Kenya for health." in rendered.text
    assert rendered.spec_ids == ()


def test_a_qualifier_refusal_preserves_its_meaning_when_detail_is_shed_or_folded() -> None:
    reading = SearchReading.from_part(
        {
            "variable": "aid",
            "status": "no_data",
            "reason": "qualifier_not_bound",
            "unbound_qualifiers": ["HIV " * 100],
            "flagged_match": "Health aid " * 100,
        }
    )

    detail_shed = render_readings([reading], budget=350).text
    folded = render_readings([reading, reading], budget=400).text

    assert "refused phrases:" in detail_shed
    assert "broader unused match:" in detail_shed
    assert CUT_MARKER in detail_shed
    assert "refused phrases:" in folded
    assert "broader unused match:" in folded
    assert len(folded.splitlines()) == 3


_WEAK = {"code": "retrieval_score_weak", "severity": "info"}
_CLOSEST = {"code": "closest_match", "text": "You asked for X. This shows Y."}
_CRS = "provenance/OECDCreditorReportingSystem"
_LOOSE_BLOCK = {
    "resolved": {
        "facets": {"provenance": {"ref": _CRS, "account": "provider"}},
        "sentence_plan": [
            {"kind": "slot", "text": "Health aid", "segment": "heading"},
            {"kind": "text", "text": ", 2015 to 2020.", "segment": "heading"},
            {"kind": "text", "text": " ", "segment": "byline"},
            {"kind": "slot", "text": "US dollars", "segment": "byline"},
            {"kind": "text", "text": " · ", "segment": "byline"},
            {"kind": "slot", "text": "OECD CRS", "segment": "byline"},
        ],
    }
}


@pytest.mark.parametrize(
    ("reading", "planned", "expected"),
    [
        pytest.param(
            {"warnings": [_WEAK], "fetch": {"summary": "6 observations"}},
            False,
            [
                'The closest series to "aid for health" is a loose match: Health aid, 2015 to '
                "2020 (US dollars, OECD CRS), with no donor or recipient detail."
            ],
            id="weak-and-fetched",
        ),
        pytest.param(
            {"status": "definite", "departures": [_CLOSEST], "fetch": {"summary": "6"}},
            False,
            [
                'The closest series to "aid for health" is a loose match: Health aid, 2015 to '
                "2020 (US dollars, OECD CRS), with no donor or recipient detail."
            ],
            id="closest-match-departure",
        ),
        pytest.param(
            {"warnings": [_WEAK], "roles": ["destination"], "fetch": {"summary": "6"}},
            False,
            [
                'The closest series to "aid for health" is a loose match: Health aid, 2015 to '
                "2020 (US dollars, OECD CRS)."
            ],
            id="a-flow-side-is-bound",
        ),
        pytest.param(
            {"warnings": [_WEAK], "open_axes": [{"column": "origin"}], "fetch": {"summary": "6"}},
            False,
            [
                'The closest series to "aid for health" is a loose match: Health aid, 2015 to '
                "2020 (US dollars, OECD CRS)."
            ],
            id="a-flow-side-is-open",
        ),
        pytest.param(
            {"warnings": [_WEAK]},
            True,
            [
                'The closest series to "aid for health" is a loose match: Health aid, 2015 to '
                "2020 (US dollars, OECD CRS), with no donor or recipient detail."
            ],
            id="weak-and-planned",
        ),
        pytest.param({"warnings": [_WEAK]}, False, [], id="weak-and-unused"),
        pytest.param(
            {"status": "definite", "warnings": [_WEAK], "fetch": {"summary": "6"}},
            True,
            [],
            id="weak-but-definite",
        ),
        pytest.param(
            {"warnings": [_WEAK], "fetch": {"refusal_code": "empty_result"}},
            False,
            [],
            id="weak-and-refused",
        ),
        pytest.param({"fetch": {"summary": "6 observations"}}, False, [], id="a-close-match"),
    ],
)
def test_a_loose_match_the_turn_used_is_noted_with_what_it_covers_and_lacks(
    reading: dict[str, Any], planned: bool, expected: list[str]
) -> None:
    stored = {
        "text": "aid for health",
        "status": "chosen",
        "spec_id": "spec_h",
        "asked_roles": ["recipient"],
        **reading,
    }
    plans = [{"sources": [{"spec_id": "spec_h"}]}] if planned else []

    notes = loose_match_notes([stored], specs={"spec_h": _LOOSE_BLOCK}, plans=plans)

    assert notes == expected


_USD = {"ref": "undata/UNIT_MEASURE-CR_USD", "label": "United States dollars"}
_WDI = {"ref": "dc/base/WorldDevelopmentIndicators"}
_EARTH = {"axis": "observationAbout", "members": [{"ref": "Earth", "label": "World"}]}
_NO_PARTIES = ", with no donor or recipient detail"
_WORLDWIDE = ", a worldwide total with no breakdown by country"


@pytest.mark.parametrize(
    ("resolved", "asked_roles", "lacks"),
    [
        pytest.param(
            {"facets": {"provenance": {"ref": "undata/p/SDG"}, "unit": _USD}},
            ["donor", "recipient"],
            _NO_PARTIES,
            id="parties-asked-of-a-currency-series-outside-a-flow-table",
        ),
        pytest.param(
            {"facets": {"provenance": _WDI, "unit": _USD}},
            [],
            "",
            id="no-party-asked-of-a-currency-series",
        ),
        pytest.param(
            {"facets": {"provenance": _WDI, "unit": {"ref": "Year"}}},
            ["recipient"],
            "",
            id="a-party-asked-of-a-unit-that-is-no-currency",
        ),
        pytest.param(
            {"facets": {"provenance": {"ref": "undata/p/SDG"}}},
            ["recipient"],
            "",
            id="a-party-asked-of-no-unit-and-no-flow-table",
        ),
        pytest.param(
            {"facets": {"provenance": {"ref": "provenance/NewFlows", "account": "provider"}}},
            ["recipient"],
            _NO_PARTIES,
            id="a-party-asked-of-no-unit-in-a-provider-flows-table",
        ),
        pytest.param({"facets": {}}, ["recipient"], "", id="a-block-that-names-no-dataset-or-unit"),
        pytest.param(
            {"facets": {"provenance": {"ref": "undata/p/SDG"}, "unit": _USD}, "scope": _EARTH},
            [],
            _WORLDWIDE,
            id="a-worldwide-series-and-no-party-asked",
        ),
        pytest.param(
            {"facets": {"provenance": {"ref": "undata/p/SDG"}, "unit": _USD}, "scope": _EARTH},
            ["donor"],
            ", a worldwide total with no breakdown by country and no donor or recipient detail",
            id="a-worldwide-series-and-a-party-asked",
        ),
        pytest.param(
            {"facets": {"provenance": _WDI, "unit": _USD}},
            ["creditor"],
            ", with no creditor or debtor detail",
            id="a-creditor-asked",
        ),
        pytest.param(
            {"facets": {"provenance": _WDI, "unit": _USD}},
            ["importer", "exporter"],
            ", with no exporter or importer detail",
            id="trade-parties-asked",
        ),
        pytest.param(
            {"facets": {"provenance": _WDI, "unit": _USD}},
            ["debtor", "donor"],
            ", with no creditor, debtor, donor, or recipient detail",
            id="parties-of-two-flows-asked",
        ),
        pytest.param(
            {
                "facets": {"provenance": _WDI, "unit": _USD},
                "scope": {
                    "axis": "observationAbout",
                    "members": [{"ref": "Earth"}, {"ref": "country/KEN"}],
                },
            },
            [],
            "",
            id="a-scope-of-more-than-the-world",
        ),
    ],
)
def test_a_loose_match_states_what_its_series_lacks(
    resolved: dict[str, Any], asked_roles: list[str], lacks: str
) -> None:
    block = {"resolved": {**_LOOSE_BLOCK["resolved"], **resolved}}
    stored = {
        "text": "health spending",
        "status": "chosen",
        "spec_id": "spec_h",
        "warnings": [_WEAK],
        "asked_roles": asked_roles,
        "fetch": {"summary": "6 observations"},
    }

    assert loose_match_notes([stored], specs={"spec_h": block}, plans=[]) == [
        'The closest series to "health spending" is a loose match: Health aid, 2015 to 2020 '
        f"(US dollars, OECD CRS){lacks}."
    ]


def test_a_loose_match_with_no_block_is_described_by_its_resolved_sentence() -> None:
    stored = {
        "text": "aid for health",
        "status": "chosen",
        "spec_id": "spec_h",
        "sentence": "Health aid, 2015 to 2020. US dollars · OECD CRS.",
        "warnings": [_WEAK],
        "fetch": {"summary": "6 observations"},
    }

    assert loose_match_notes([stored], specs={}, plans=[]) == [
        'The closest series to "aid for health" is a loose match: Health aid, 2015 to 2020. '
        "US dollars · OECD CRS."
    ]


def test_a_stored_decision_carrying_an_undeclared_key_still_loads() -> None:
    """A ledger row written when a decision also recorded `source_spec_id` loads."""
    stored = PlanRecord.from_plan(_plan("france_guatemala_join")).model_dump(mode="json")
    assert stored["decisions"]
    for decision in stored["decisions"]:
        decision["source_spec_id"] = _BILATERAL_SPEC

    record = PlanRecord.model_validate(stored)

    assert [d.slot for d in record.decisions] == [d["slot"] for d in stored["decisions"]]
    assert "source_spec_id" not in record.model_dump(mode="json")["decisions"][0]


def test_plan_record_keeps_translator_source_account_across_turns():
    plan, _ = _top_donors()
    assert plan.workflow is not None
    source = plan.workflow.sources[0].model_copy(
        update={"provenance_ref": "provenance/CRS", "provenance_account": "provider"}
    )
    plan = plan.model_copy(
        update={"workflow": plan.workflow.model_copy(update={"sources": (source,)})}
    )
    record = PlanRecord.model_validate(PlanRecord.from_plan(plan).model_dump(mode="json"))
    reading = record.source_readings(observed_at=datetime(2026, 10, 10, tzinfo=UTC))[0]
    assert reading.provenance_ref == "provenance/CRS"
    assert reading.provenance_account == "provider"


def test_plan_record_names_the_requirements_the_model_wrote(decision: Any) -> None:
    """`debt_history` is code's copy of `debt` for a rolling growth. The record has
    one step, source and period for `debt`, and one warning, which names `debt`."""
    record = PlanRecord.from_plan(stored_split_plan(decision))

    assert [step.id for step in record.steps] == ["debt", "total", "last_five"]
    assert [source.spec_id for source in record.sources] == [SPEC_DEBT]
    assert [period.requirement_ids for period in record.periods] == [("debt",)]
    assert [(warning.code, warning.requirement_id) for warning in record.warnings] == [
        ("window_short", "debt")
    ]


_USD = {"basis": "fallback", "ref": "CurrencyUSD", "label": "US Dollar", "currency": "USD"}
_CONSTANT_OFFER = {"spec_id": "spec_c", "label": "constant prices"}
_SEVERAL_YEARS = {"start": 2015, "end": 2023, "source": "requested"}
_BOTH_BASES = [
    {"prices": "current", "via": "served"},
    {"prices": "constant", "via": "unit_request"},
]
_CONVERSION = {
    "currencies": [
        {
            "code": "USD",
            "noun": "US dollars",
            "current_years": {"start_year": 2000, "end_year": 2023},
            "constant_years": {"start_year": 2000, "end_year": 2023},
            "base_year_min": 2000,
            "base_year_max": 2023,
        }
    ],
    "default_base_year": 2023,
}


@pytest.mark.parametrize(
    ("window", "unit", "unit_request", "other_prices", "options"),
    [
        (
            _SEVERAL_YEARS,
            _USD,
            None,
            [],
            [{"label": "current prices"}, {"label": "constant prices"}],
        ),
        (
            _SEVERAL_YEARS,
            _USD,
            None,
            [_CONSTANT_OFFER],
            [{"label": "current prices"}, _CONSTANT_OFFER],
        ),
        (
            _SEVERAL_YEARS,
            {
                **_USD,
                "basis": "bound",
                "request_basis": {"currency": "bound", "prices": "fallback"},
            },
            {"currency": "EUR", "prices": "current"},
            [],
            [{"label": "current prices"}, {"label": "constant prices"}],
        ),
        ({"start": 2023, "end": 2023, "source": "requested"}, _USD, None, [_CONSTANT_OFFER], []),
        (
            _SEVERAL_YEARS,
            {
                "basis": "bound",
                "ref": "ConstantUSD_2022",
                "label": "Constant US Dollar",
                "request_basis": {"currency": "bound", "prices": "bound", "base_year": "bound"},
            },
            {"currency": "USD", "prices": "constant", "base_year": 2022},
            [],
            [],
        ),
        (
            _SEVERAL_YEARS,
            {**_USD, "basis": "bound", "request_basis": {"currency": "bound", "prices": "bound"}},
            {"currency": "USD", "prices": "current"},
            [],
            [],
        ),
        (_SEVERAL_YEARS, {"basis": "fallback", "ref": "Year", "label": "Years"}, None, [], []),
        (_SEVERAL_YEARS, {"basis": "fallback", "ref": "ConstantUSD_2022"}, None, [], []),
        (None, _USD, None, [], []),
    ],
    ids=[
        "several-years-unstated",
        "several-years-unstated-with-offer",
        "currency-stated-prices-unstated",
        "one-year",
        "stated-constant",
        "stated-current",
        "not-money",
        "native-constant",
        "no-window",
    ],
)
def test_prices_are_open_over_several_years_of_current_money_the_user_left_unpriced(
    window: dict[str, Any] | None,
    unit: dict[str, Any],
    unit_request: dict[str, Any] | None,
    other_prices: list[dict[str, str]],
    options: list[dict[str, str]],
) -> None:
    identity: dict[str, Any] = {}
    if unit_request is not None:
        identity["facets"] = {"unit": {"state": "value", "request": unit_request}}
    block = {
        "spec_id": "spec_a",
        "definition": {"identity": identity},
        "resolved": {
            "facets": {"unit": unit},
            "price_bases": _BOTH_BASES,
            "unit_conversion": _CONVERSION,
        },
    }

    assert open_prices(block, window=window, other_prices=other_prices) == options


def _open_block(**resolved: Any) -> dict[str, Any]:
    """A part whose prices are open by every check but the price_bases gate."""
    return {
        "spec_id": "spec_a",
        "definition": {"identity": {}},
        "resolved": {"facets": {"unit": _USD}, **resolved},
    }


@pytest.mark.parametrize(
    ("resolved", "other_prices", "form"),
    [
        ({"price_bases": _BOTH_BASES, "unit_conversion": _CONVERSION}, [], "unit"),
        ({"price_bases": _BOTH_BASES}, [_CONSTANT_OFFER], "options"),
        ({"price_bases": _BOTH_BASES}, [{"label": "constant prices"}], "closed"),
        ({"price_bases": _BOTH_BASES}, [], "closed"),
        ({"price_bases": [{"prices": "current", "via": "served"}]}, [_CONSTANT_OFFER], "closed"),
        ({"price_bases": []}, [_CONSTANT_OFFER], "closed"),
        ({"unit_conversion": _CONVERSION}, [_CONSTANT_OFFER], "closed"),
    ],
    ids=[
        "convertible",
        "alternative-route-with-spec-id",
        "alternative-route-without-spec-id",
        "no-route-to-constant-data",
        "current-served-alone",
        "not-money",
        "price_bases-absent",
    ],
)
def test_prices_form_is_closed_unless_the_harness_can_serve_both_bases(
    resolved: dict[str, Any], other_prices: list[dict[str, str]], form: str
) -> None:
    block = _open_block(**resolved)

    assert prices_form(block, window=_SEVERAL_YEARS, other_prices=other_prices) == form
    assert bool(open_prices(block, window=_SEVERAL_YEARS, other_prices=other_prices)) == (
        form != "closed"
    )


def test_a_stored_reading_carrying_a_category_reads_back() -> None:
    """A turn record that a newer revision wrote with `category` still loads."""
    reading = SearchReading.model_validate(
        {
            "text": "aid",
            "status": "no_data",
            "refusal_code": "role_not_resolved",
            "category": "unresolved",
        }
    )

    assert reading.category == "unresolved"
    assert SearchReading.model_validate(reading.model_dump()) == reading


# dev Search's block for US total ODA, net disbursements, 2010 to 2023, in
# current US dollars, with the units it converts into: US dollars in constant
# prices at a base year from 1960 to 2025, completing to 2024
# (`fixtures/share_wholes_through_search.json`).
_US_TOTAL = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "share_wholes_through_search.json").read_text()
)["us_total"]["part"]
_TREND = {"start": 2010, "end": 2022, "source": "requested"}


def _us_total(**resolved: Any) -> dict[str, Any]:
    """`_US_TOTAL` with each of `resolved` set on its `resolved` block, `None` removing a key."""
    block = copy.deepcopy(_US_TOTAL)
    for key, value in resolved.items():
        if value is None:
            block["resolved"].pop(key, None)
        else:
            block["resolved"][key] = value
    return block


def _usd_range(high: int) -> dict[str, Any]:
    """`_US_TOTAL`'s conversion with US dollars alone, its base years ending at `high`."""
    conversion = copy.deepcopy(_US_TOTAL["resolved"]["unit_conversion"])
    conversion["currencies"] = [
        {**currency, "base_year_max": high}
        for currency in conversion["currencies"]
        if currency["code"] == "USD"
    ]
    return conversion


def _sibling_block() -> dict[str, Any]:
    """`_US_TOTAL` served in constant prices only as another reading, `spec_c`,
    whose unit id names constant 2022 US dollars."""
    block = _us_total(
        unit_conversion=None,
        price_bases=[
            {"prices": "current", "via": "served"},
            {"prices": "constant", "via": "alternative"},
        ],
    )
    identity = {
        **block["definition"]["identity"],
        "facets": {"unit": {"state": "value", "ref": "ConstantUSD_2022"}},
    }
    block["resolved"]["alternative_measures"] = [
        {
            "axis": "unit",
            "label": "constant prices",
            "definition": {"spec_id": "spec_c", "identity": identity},
        }
    ]
    return block


def _bound_prices() -> dict[str, Any]:
    block = _us_total()
    block["resolved"]["facets"]["unit"]["request_basis"] = {"prices": "bound"}
    return block


def _native_constant() -> dict[str, Any]:
    block = _us_total()
    block["resolved"]["facets"]["unit"]["ref"] = "ConstantUSD_2022"
    return block


def _in_euros() -> dict[str, Any]:
    """`_US_TOTAL` as Search reads it in current euros, by the request form."""
    block = _us_total()
    block["definition"]["identity"]["facets"] = {
        "unit": {"state": "value", "request": {"currency": "EUR", "prices": "current"}}
    }
    return block


_CONSTANT_2024 = UnitChoice(currency="USD", prices=UnitPrices.CONSTANT, base_year=2024)


@pytest.mark.parametrize(
    ("blocks", "window", "other_prices", "expected"),
    [
        ([_us_total()], _TREND, [], PriceDefault(_CONSTANT_2024, "unit_request")),
        (
            [_us_total(unit_conversion={**_usd_range(2025), "default_base_year": 2030})],
            _TREND,
            [],
            PriceDefault(_CONSTANT_2024.model_copy(update={"base_year": 2025}), "unit_request"),
        ),
        (
            [_us_total(), _us_total(unit_conversion=_usd_range(2023))],
            _TREND,
            [],
            PriceDefault(_CONSTANT_2024.model_copy(update={"base_year": 2023}), "unit_request"),
        ),
        (
            [_sibling_block()],
            _TREND,
            [_CONSTANT_OFFER],
            PriceDefault(
                _CONSTANT_2024.model_copy(update={"base_year": 2022}), "sibling", "spec_c"
            ),
        ),
        ([_us_total()], {"start": 2022, "end": 2022, "source": "elected"}, [], "single_period"),
        ([_us_total()], None, [], "single_period"),
        ([_bound_prices()], _TREND, [], "prices_bound"),
        ([_native_constant()], _TREND, [], "not_current_money"),
        ([_us_total(price_bases=None)], _TREND, [], "bases_not_listed"),
        (
            [_us_total(price_bases=[{"prices": "current", "via": "served"}])],
            _TREND,
            [],
            "constant_not_served",
        ),
        (
            [_us_total(), _us_total(price_bases=[{"prices": "current", "via": "served"}])],
            _TREND,
            [],
            "constant_not_served",
        ),
        ([_us_total(), _in_euros()], _TREND, [], "no_shared_unit"),
    ],
    ids=[
        "trend-in-current-dollars",
        "default-base-year-clamped",
        "parts-share-the-base-years-both-serve",
        "constant-reading-offered",
        "one-year",
        "no-window",
        "prices-the-user-stated",
        "already-constant",
        "price-bases-absent",
        "current-only",
        "one-part-current-only-moves-none",
        "parts-in-different-currencies",
    ],
)
def test_a_trend_in_current_money_defaults_to_constant_prices(
    blocks: list[dict[str, Any]],
    window: dict[str, Any] | None,
    other_prices: list[dict[str, str]],
    expected: PriceDefault | str,
) -> None:
    """Figures read over several years in current money whose prices the user
    left open default to constant prices at the latest base year every part
    serves, or to the constant reading Search offers beside the part; any
    other part stays in the prices it is served in, with the reason."""
    found = price_default(blocks, window=window, other_prices=other_prices)

    if isinstance(expected, str):
        assert found == NoPriceDefault(expected)
    else:
        assert found == expected


def test_the_recorded_trend_block_is_one_whose_prices_are_open() -> None:
    """The control: dev Search's US total ODA block over 2010 to 2022 asks its
    prices in the "unit" form, served in current US dollars."""
    assert prices_form(_US_TOTAL, window=_TREND, other_prices=[]) == "unit"


def test_a_scope_choice_counts_the_options_served_for_some_years_apart() -> None:
    part = _scoped_part()
    basis = next(c for c in part["scope"]["choices"] if c["axis"] == "measure_basis")
    grant = next(o for o in basis["options"] if o["option_id"] == "measure_basis:grant_equivalent")
    grant["availability"] = {"status": "partial", "detail": {}}

    text = render_readings([SearchReading.from_part(part)], budget=10_000).text

    assert (
        "   scope measure_basis: measure_basis:gross gross disbursements "
        "(default; 0 of 2 other options available, 1 partial)"
    ) in text.splitlines()


_COUNTS = [CandidateReading(spec_id=f"spec_{n}", label=f"count {n}") for n in "ab"]
_PRICES = [CandidateReading(spec_id="spec_p", label="constant prices")]


@pytest.mark.parametrize(
    ("cap", "text"),
    [
        pytest.param(
            None,
            "counted as gross; other counts: count a [spec_a], count b [spec_b]; "
            "other prices: constant prices [spec_p]",
            id="no-cap",
        ),
        pytest.param(
            64,
            "counted as gross; other counts: count a [spec_a]",
            id="the-second-count-is-left-out-whole-and-every-offer-after-it",
        ),
        pytest.param(20, "", id="nothing-fits"),
    ],
)
def test_a_count_text_leaves_out_an_offer_past_the_cap_whole_with_every_offer_after_it(
    cap: int | None, text: str
) -> None:
    assert measure_choice_text("gross", _COUNTS, other_prices=_PRICES, cap=cap) == text


def test_a_count_text_lists_no_prices_once_a_count_was_left_out() -> None:
    """The prices would fit the cap on their own; they follow a left-out count, so go too."""
    counts = [
        CandidateReading(spec_id="spec_a", label="a"),
        CandidateReading(spec_id="spec_b", label="b" * 60),
    ]
    prices = [CandidateReading(spec_id="spec_p", label="p")]

    text = measure_choice_text("gross", counts, other_prices=prices, cap=80)

    assert text == "counted as gross; other counts: a [spec_a]"


_SPEC = "spec_" + "1" * 32
_REFUSED_AT = datetime(2026, 10, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    ("code", "settled_at", "in_force"),
    [
        pytest.param(
            "upstream_version_changed", datetime(2026, 10, 2, tzinfo=UTC), False, id="settled-after"
        ),
        pytest.param(
            "upstream_version_changed", datetime(2026, 9, 30, tzinfo=UTC), True, id="settled-before"
        ),
        pytest.param("upstream_version_changed", None, True, id="settled-at-no-known-time"),
        pytest.param(
            "unsupported_scope", datetime(2026, 10, 2, tzinfo=UTC), True, id="not-recoverable"
        ),
    ],
)
def test_a_recoverable_refusal_is_lifted_only_by_a_search_settling_on_the_spec_after_it(
    code: str, settled_at: datetime | None, in_force: bool
) -> None:
    refused = [RefusedSpec(spec_id=_SPEC, code=code, refused_at=_REFUSED_AT)]

    assert refusals_in_force(refused, [(_SPEC, settled_at)]) == (
        frozenset({_SPEC}) if in_force else frozenset()
    )
