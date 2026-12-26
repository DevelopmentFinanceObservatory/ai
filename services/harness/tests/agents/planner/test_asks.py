"""What a refused draft says of each step and ask, and what each ask of an entry that ended
without a plan came to (`harness.agents.planner.asks`)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from evals.planner_entry import recordings
from harness.agents.host import adapter as planner_adapter
from harness.agents.host.answers import RunEnd, ended
from harness.agents.planner.asks import SentDraft, ask_outcomes
from harness.agents.planner.carried import from_draft
from harness.agents.planner.draft.model import Declined, Draft, Problem
from harness.agents.planner.prompt.refusals import (
    SAY_CHARS,
    admission_problems,
    translation_problems,
)
from harness.agents.planner.run import MinimalRun
from harness.cards.plan_card.sentence_tables import DECLINE_REASONS, refusal_clause
from harness.pipeline.compilation.issues import CompileIssueCode
from harness.plan.model.requirements import UnsupportedOperation
from harness.plan.state.plan_slots import ASKS_STATE_KEY
from harness.tools.asks import AskedOutput

from ...support.agents.planner_entry import run_minimal

# A reading open on the donor side: what each donor gave Kenya, year by year.
_TASK = "rank-donor-each-year-kenya"
_SPEC = "spec_af1bf0f"
_ODA = {"id": "oda", "op": "read"}
_TOTAL = {"id": "total", "op": "aggregate", "of": "oda"}
_YEARS = {"from": "2018", "to": "2022"}


def _change(id_: str, of: str, *asks: int) -> dict[str, Any]:
    return {"id": id_, "op": "change_over", "of": of, "change": "absolute", "ask": [*asks]} | _YEARS


async def _entry(
    monkeypatch: pytest.MonkeyPatch, asks: list[AskedOutput], *drafts: list[dict[str, Any]]
) -> tuple[list[list[dict[str, Any]]], MinimalRun, RunEnd]:
    """The problems each of `drafts` was answered with, the run's record and how it ended."""
    [spec] = {
        word
        for word in str(recordings.load_recording(_TASK)).replace("'", " ").split()
        if word.startswith(_SPEC) and len(word) == 37
    }
    runs: list[tuple[MinimalRun, RunEnd]] = []

    def recorded(run: MinimalRun) -> RunEnd:
        runs.append((run, ended(run)))
        return runs[-1][1]

    monkeypatch.setattr(planner_adapter, "ended", recorded)
    script = [
        [("plan", {"steps": [s | {"spec": spec} if s["op"] == "read" else s for s in steps]})]
        for steps in drafts
    ]
    await run_minimal(script, task_id=_TASK, asks=asks)
    [(run, end)] = runs
    return run.answers, run, end


_PEAK = {"id": "peak", "op": "aggregate", "of": "oda", "how": "max"}
_GAP = {"id": "gap", "op": "compare", "of": "total", "with": "peak"}
_RATIO = {"id": "ratio", "op": "share_of", "of": "drop", "per": "drop_open", "how": "ratio"}
_ASKED = _RATIO | {"ask": [0]}


@pytest.mark.parametrize(
    ("asks", "steps", "step", "code", "said", "remedy", "added"),
    [
        (
            2,
            [_ODA | {"ask": [0]}, _TOTAL | {"ask": [1]}],
            "oda",
            "result_scope_unstated",
            "beside total, which totals them",
            "Take ask 0 off oda, and put ask 0 on total.",
            [],
        ),
        (
            1,
            [_ODA, _TOTAL, _change("drop", "total"), _change("drop_open", "oda"), _ASKED],
            "ratio",
            "invalid_plan",
            "oda holds every donor, not totalled",
            "Compute drop_open from total, which totals oda.",
            [],
        ),
        (
            1,
            [_ODA, _PEAK, _change("drop", "peak"), _change("drop_open", "oda"), _ASKED],
            "ratio",
            "invalid_plan",
            "oda holds every donor, not totalled",
            "Total oda first: add oda_total, and compute drop_open from it.",
            ["oda_total"],
        ),
        (
            1,
            [_ODA, _TOTAL, _PEAK, _GAP, _change("gap_drop", "gap", 0)],
            "gap_drop",
            "operation_unsupported",
            "computes from gap",
            "put ask 0 in declined with why calculation_over_combined, and plan the rest.",
            [],
        ),
    ],
    ids=["beside-another-asks", "total-held", "no-total", "over-a-comparison"],
)
async def test_a_refusal_names_the_step_the_ask_and_what_to_change(
    monkeypatch: pytest.MonkeyPatch,
    asks: int,
    steps: list[dict[str, Any]],
    step: str,
    code: str,
    said: str,
    remedy: str,
    added: list[str],
) -> None:
    answers, _, _ = await _entry(
        monkeypatch, [AskedOutput(text=f"q{n}", over=["donor"]) for n in range(asks)], *[steps] * 3
    )

    [found] = answers[0]
    assert (found["step"], found["code"], found["asks"]) == (step, code, [0])
    assert said in found["say"] and found["say"].endswith(remedy)
    assert [fix["id"] for fix in found.get("fix", ())] == added
    assert "cause" not in found


_US = {"name": "United States", "role": "donor"}
_REST = {"id": "rest", "op": "aggregate", "of": "oda", "without": [_US]}
_LEFT_OUT = [_ODA, _TOTAL, _REST, _change("all_change", "total"), _change("rest_change", "rest", 0)]
_KEPT = [
    {"id": "us", "op": "filter", "of": "oda", "keep": ["United States"]},
    {"id": "us_total", "op": "aggregate", "of": "us"},
    _change("us_change", "us_total"),
]
_LESS = {"id": "less", "op": "compare", "of": "all_change", "with": "rest_change"}


def _part(of: str, per: str, how: str = "share") -> dict[str, Any]:
    return {"id": "part", "op": "share_of", "of": of, "per": per, "how": how, "ask": [1]}


_PART_REFUSED = [*_LEFT_OUT, _LESS, _part("less", "all_change")]


@pytest.mark.parametrize(
    ("refused", "corrected", "admitted"),
    [
        (_PART_REFUSED, [*_LEFT_OUT, *_KEPT, _part("us_change", "all_change")], True),
        (_PART_REFUSED, [*_LEFT_OUT, *_KEPT[:2], _part("us_total", "total")], False),
        (_PART_REFUSED, [*_LEFT_OUT, *_KEPT, _part("us_change", "all_change", "ratio")], False),
        (_PART_REFUSED, [*_LEFT_OUT, *_KEPT[:2], _change("us_change", "us_total", 1)], False),
        (
            [*_LEFT_OUT, _LESS, _change("less_change", "less", 1)],
            [*_LEFT_OUT, *_KEPT[:2], _change("us_change", "us_total", 1)],
            False,
        ),
    ],
    ids=["same-share", "share-of-levels", "ratio", "no-share", "change-of-another-figure"],
)
async def test_an_ask_refused_a_calculation_is_answered_only_by_that_calculation(
    monkeypatch: pytest.MonkeyPatch,
    refused: list[dict[str, Any]],
    corrected: list[dict[str, Any]],
    admitted: bool,
) -> None:
    held = recordings.load_recording(_TASK)
    held["translation"]["resolved"] = {
        "United States": {"dcid": "country/USA", "name": "United States", "entity_type": "country"}
    }
    monkeypatch.setattr(recordings, "load_recording", lambda _: held)
    asks = [AskedOutput(text=text, over=["donor"]) for text in ("change without", "part")]

    answers, _, end = await _entry(monkeypatch, asks, refused, *[corrected] * 2)

    assert [(found["code"], found["asks"]) for found in answers[0]] == [
        ("operation_unsupported", [1])
    ]
    if admitted:
        assert answers[1:] == [] and end.plan is not None
    else:
        assert [(found["code"], found["asks"]) for found in answers[1]] == [
            ("decline_missing", [1])
        ]


async def test_asks_a_marked_read_only_feeds_are_sound_beside_one_that_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asks = [AskedOutput(text=text, over=["donor"]) for text in ("total", "drop", "gap's drop")]
    steps = [_ODA | {"ask": [0, 1, 2]}, _TOTAL | {"ask": [0]}, _change("drop", "total", 1)]
    steps += [_PEAK, _GAP, _change("gap_drop", "gap", 2)]

    _, run, _ = await _entry(monkeypatch, asks, *[steps] * 3)

    assert [each.sound for each in run.ask_outcomes] == [True, True, False]
    assert run.sound_part is not None and run.sound_part[1] == (0, 1)


_BAD_MEAN = {"id": "mean", "op": "aggregate", "of": "oda", "how": "middle"}


@pytest.mark.parametrize(
    ("steps", "failed", "code"),
    [
        ([_BAD_MEAN | {"ask": [2]}], {2: "mean"}, "bad_value"),
        ([_BAD_MEAN, _change("mean_drop", "mean", 2)], {2: "mean"}, "bad_value"),
        ([_BAD_MEAN | {"ask": [1, 2]}], {1: "mean", 2: "mean"}, "bad_value"),
        ([_change("lost_drop", "lost", 2)], {2: "lost_drop"}, "unknown_step"),
        ([_PEAK, _PEAK | {"ask": [2]}], {2: "peak"}, "duplicate_id"),
    ],
    ids=["its-own", "under-its-answer", "shared", "no-such-step", "id-taken"],
)
async def test_an_invalid_step_fails_only_the_asks_that_rest_on_it(
    monkeypatch: pytest.MonkeyPatch,
    steps: list[dict[str, Any]],
    failed: dict[int, str],
    code: str,
) -> None:
    asks = [AskedOutput(text=text, over=["donor"]) for text in ("total", "drop", "other")]
    sound = [_ODA, _TOTAL | {"ask": [0]}, _change("drop", "total", 1)]

    _, run, _ = await _entry(monkeypatch, asks, *[[*sound, *steps]] * 3)

    assert {each.ask: each.step for each in run.ask_outcomes if not each.sound} == failed
    assert {each.code for each in run.ask_outcomes if not each.sound} == {code}
    assert run.sound_part is not None
    assert run.sound_part[1] == tuple(ask for ask in range(3) if ask not in failed)


async def test_an_entry_records_what_each_of_its_asks_came_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two asks are sound in the last draft that settles them and one fails. The first is
    dropped by the last draft, so the draft before it settles it."""
    asks = [AskedOutput(text=text, over=["donor"]) for text in ("total", "drop", "gap's drop")]
    whole = [_ODA, _TOTAL | {"ask": [0]}, _change("drop", "total", 1), _PEAK, _GAP]
    whole += [_change("gap_drop", "gap", 2)]
    without_total = [step | {"ask": []} if step["id"] == "total" else step for step in whole]

    _, run, end = await _entry(monkeypatch, asks, whole, whole, without_total)

    total, drop, gap = run.ask_outcomes
    assert total.sound and drop.sound and not gap.sound
    assert total.draft is not None and drop.draft is not None
    assert [step.ask for step in total.draft.steps if step.id == "total"] == [(0,)]
    assert [step.ask for step in drop.draft.steps if step.id == "total"] == [()]
    assert (gap.code, gap.step) == ("operation_unsupported", "gap_drop")
    assert "computes from gap" in gap.reason
    assert gap.why == DECLINE_REASONS[UnsupportedOperation.CALCULATION_OVER_COMBINED]
    assert end.plan is None
    assert [said["could_be_planned"] for said in end.asks] == [True, True, False]
    told = {"reason": gap.why, "for_next_brief": gap.reason}
    assert end.asks[2] | told == end.asks[2]


@pytest.mark.parametrize(
    ("refused", "across", "remedy"),
    [
        ("share", ["donor"], "Total part first: add part_total, and compute share from it."),
        ("all", [], "Total all first: add all_total, and compute share from it."),
        ("share", [], "To fix, change the step or what it reads."),
    ],
    ids=["the-step", "the-read", "one-party"],
)
def test_a_repair_reaches_the_model_whole_after_a_long_reason(
    refused: str, across: list[str], remedy: str
) -> None:
    """A side holding several members names the read with no total; any other repair ends
    the text whole, however long the compiler's reason runs."""
    share = {"id": "share", "kind": "share_of", "numerator": {"input_id": "part"}}
    share |= {"denominator": {"input_id": "all"}}
    reads = [{"id": id_, "kind": "dataset", "across": across} for id_ in ("part", "all")]
    refusal = {"outcome": "invalid_input", "kind": "requirement_needs_repair"}
    refusal |= {"requirement_id": refused, "reason": "holds several " + "members, " * 100}
    refusal |= {"constraint": CompileIssueCode.ENTITY_REQUIRED.value}

    [found] = translation_problems(
        refusal,
        ("part", "all", "share"),
        arguments={"evidence_requirements": [*reads, share]},
    )

    assert len(found["say"]) <= SAY_CHARS
    assert found["say"].endswith(remedy)
    assert found["step"] == "share"


_LONG = "K" * 20_000


@pytest.mark.parametrize(
    "found",
    [
        from_draft(Problem(_LONG, _LONG, "unknown_step", f"no step {_LONG!r}: name a step")),
        from_draft(Problem("a", "of", "unknown_step", "name a step", ({"id": "a", "of": _LONG},))),
        translation_problems(
            {
                "outcome": "invalid_input",
                "kind": "requirement_needs_repair",
                "requirement_id": "read",
                "reason": _LONG,
            }
        )[0],
        admission_problems(
            {"code": "invalid_plan", "message": f"Invalid plan data: {_LONG}: name a step"}, {}
        )[0],
    ],
    ids=["draft", "fix", "translation", "admission"],
)
def test_a_name_the_model_wrote_is_repeated_within_a_bound(found: dict[str, Any]) -> None:
    """However long a name a refusal quotes, the problem and the reason kept for the ask stay
    short, and the text still ends with what to change."""
    assert len(json.dumps(found)) < 3_000
    assert found["say"].endswith(("name a step", "reads."))


async def test_an_ask_declined_in_the_planners_own_words_claims_no_cause() -> None:
    draft = Draft(declined=(Declined(ask=0, why=_LONG),))

    async def admit(*_: Any) -> dict[str, Any]:
        raise AssertionError("a declined ask is not judged")

    [outcome] = await ask_outcomes([SentDraft(draft)], {ASKS_STATE_KEY: ["the ask"]}, admit)

    said = outcome.said()
    assert not outcome.sound and "code" not in said and _LONG[:80] not in str(said)
    # The plan card's clause for the same decline, other than what a refusal of the system's says.
    assert said["reason"] == DECLINE_REASONS[UnsupportedOperation.NO_OPERATION_COVERS]
    assert said["reason"] != refusal_clause(
        {"code": "operation_unsupported", "detail": {"operation": "no_operation_covers"}}
    )
