"""Shares of a sum of two datasets, from the planner's draft through lowering and
admission to a compiled workflow, over the `/v2` parts and definitions dfo-apis answered
for aid to Nepal by sector (`tests/fixtures/agents/aid_to_nepal_by_sector_parts.json`,
without the question, guides, options, and sentence tokens of each part).

Health aid binds its purpose to the set of the health and the population code. Each part
lists that purpose as an axis its definition binds. Germany's nine health series differ on
it alone, where the other three parts state the cooperation modality too."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from analysis_mcp.server import mcp as analysis_mcp
from data_mcp.server import mcp as data_mcp
from harness.agents.host.surface import child_executor
from harness.agents.planner.carried import proposal_arguments
from harness.agents.planner.draft.lower import lower
from harness.agents.planner.draft.model import (
    Ask,
    Draft,
    DraftError,
    Party,
    Problem,
    Reading,
    Readings,
)
from harness.cards.plan_card.display import card_rows
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.compilation.issues import CompileIssueCode, CompileResult
from harness.pipeline.results import Outcome
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.discover_source import build_discover_source
from harness.pipeline.translation.mechanical import build_translation
from harness.plan.model.plan import Plan
from harness.plan.search.answer import block_source, spec_block_view
from harness.plan.search.envelope import readable_source
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import ASKS_SLOT, PIN_SOURCES_SLOT, PinSource
from harness.plan.terms.records import EvidenceIssueCode, StatVarReading

from ...support.agents.planner_agent import _FakeToolContext, _pins, _SearchRefused
from ...support.agents.planner_tools import call_planner_tool, planner_tools
from ...support.pipeline.converted_blocks import open_axis

type Parts = Mapping[str, Mapping[str, Any]]


_PARTS: dict[str, dict[str, Any]] = json.loads(
    (
        Path(__file__).parents[2] / "fixtures" / "agents" / "aid_to_nepal_by_sector_parts.json"
    ).read_text()
)


_NAMES = {"country/DEU": "Germany", "country/NPL": "Nepal"}
_WORDS = {"provider": "donor", "recipient": "recipient"}


def _pin(held: Mapping[str, Any]) -> PinSource:
    return PinSource(
        block=spec_block_view(held["part"]),
        answer=held["part"],
        definition=held["definition"],
        settled=True,
    )


def _readings(parts: Parts) -> Readings:
    """Each of `parts` as a reading the brief lists: the parties its definition binds, and
    the side it holds open."""
    readings = {}
    for held in parts.values():
        part, roles = held["part"], held["definition"]["roles"]
        readings[_id(held)] = Reading(
            spec_id=_id(held),
            text=part["sentence"].partition(". ")[0],
            window=(2022, 2022),
            parties=tuple(
                Party(name=_NAMES[ref], role=_WORDS[role])
                for role, refs in roles.items()
                for ref in refs
            ),
            across=tuple(word for role, word in _WORDS.items() if role not in roles),
            source=readable_source(spec_block_view(part), definition=held["definition"]),
        )
    question = "Germany's share of aid to Nepal for health and education together in 2022"
    return Readings(question=question, asks=(Ask(text=question),), readings=readings)


def _id(held: Mapping[str, Any]) -> str:
    return held["part"]["dataset"]["id"]


async def _compile(steps: Sequence[Mapping[str, Any]], parts: Parts = _PARTS) -> CompileResult:
    """What `_compiled_plan` compiles `steps` to."""
    return (await _compiled_plan(steps, parts))[1]


async def _compiled_plan(
    steps: Sequence[Mapping[str, Any]], parts: Parts
) -> tuple[Plan, CompileResult]:
    """The draft `steps`, after a read of each of `parts` they use, lowered, admitted, each read discovered from its pin and compiled
    against data-mcp's and analysis-mcp's schemas."""
    ctx = _FakeToolContext()
    PIN_SOURCES_SLOT.write(ctx.state, {_id(held): _pin(held) for held in parts.values()})
    readings = _readings(parts)
    ASKS_SLOT.write(ctx.state, tuple(ask.text for ask in readings.asks))
    used = {value for step in steps for value in step.values() if isinstance(value, str)}
    reads = [
        {"id": name, "op": "read", "spec": _id(held)}
        for name, held in parts.items()
        if name in used
    ]
    lowered = lower(Draft.model_validate({"steps": [*reads, *steps]}), readings)
    admitted = call_planner_tool(
        planner_tools()["propose_plan"], tool_context=ctx, **proposal_arguments(lowered)
    )
    assert admitted["outcome"] == Outcome.OK.value, admitted
    plan = load_plan(ctx.state)
    assert plan is not None
    pins = dict(_pins(ctx))
    discover = build_discover_source(surface=cast(ToolSurface, _SearchRefused()))
    for requirement_id in pins:
        found = await discover(requirement_id=requirement_id, state=ctx.state)
        assert found["status"] == "definite", (requirement_id, found)
    shown = PIN_SOURCES_SLOT.read(ctx.state)
    discovered = {
        rid: block_source(
            cast(Any, shown[spec_id].spec_block(spec_id)), definition=shown[spec_id].definition
        )
        for rid, spec_id in pins.items()
        if spec_id is not None
    }
    tools = await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=child_executor
    ).list_tools()
    translation = build_translation(plan, {rid: s.spec_id for rid, s in discovered.items()})
    result = compile_plan(
        plan=plan,
        translation=translation,
        schemas={tool.name: tool for tool in tools},
        discovered=discovered,
    )
    update = {"translation": translation, "workflow": result.workflow}
    return plan.model_copy(update=update), result


def _sum(name: str, of: str, to: str) -> dict[str, Any]:
    return {"id": name, "op": "compare", "how": "sum", "of": of, "with": to}


def _total(name: str, of: str) -> dict[str, Any]:
    return {"id": name, "op": "aggregate", "of": of, "how": "sum"}


def _share(of: str, per: str, over: str = "donor") -> dict[str, Any]:
    return {
        "id": "share",
        "op": "share_of",
        "of": of,
        "per": per,
        "how": "share",
        "over": over,
        "ask": [0],
    }


def _water(sector: Mapping[str, Any]) -> dict[str, Any]:
    """`sector`, an education part, as one for water supply (purpose 140)."""
    held = copy.deepcopy(dict(sector))
    held["part"]["dataset"]["id"] = f"spec_{'0' * 24}{_id(sector)[-8:]}"
    held["part"]["sentence"] = held["part"]["sentence"].replace("education", "water supply")
    held["part"]["assumptions"] = []
    for name in held["part"]["names"]:
        if name["label"] == "education":
            name["label"] = "water supply"
    held["definition"]["shape"]["slots"]["crsPurpose"] = "CRSPurposeCode140"
    return held


def _to_every_recipient(sector: Mapping[str, Any]) -> dict[str, Any]:
    """`sector`, a part for every donor's aid to Nepal, as Germany's to every recipient."""
    held = copy.deepcopy(dict(sector))
    part, definition = held["part"], held["definition"]
    germany = next(n for n in _PARTS["germany_health"]["part"]["names"] if n["kind"] == "provider")
    part["names"] = [germany, *(n for n in part["names"] if n["kind"] != "recipient")]
    part["entity_axes"] = [{"role": "recipient", "members": 120}]
    definition["roles"] = {"provider": ["country/DEU"]}
    definition["open_roles"] = ["recipient"]
    return held


_WITH_WATER = {
    **_PARTS,
    "germany_water": _water(_PARTS["germany_education"]),
    "donors_water": _water(_PARTS["donors_education"]),
}
_BY_RECIPIENT = {
    **_PARTS,
    "recipients_health": _to_every_recipient(_PARTS["donors_health"]),
    "recipients_education": _to_every_recipient(_PARTS["donors_education"]),
}
_GERMANY = _sum("part", "germany_health", "germany_education")
_ALL_DONORS = [
    _total("all_health", "donors_health"),
    _total("all_education", "donors_education"),
    _sum("whole", "all_health", "all_education"),
]


@pytest.mark.parametrize(
    ("steps", "parts"),
    [
        ([_GERMANY, *_ALL_DONORS, _share("part", "whole")], _PARTS),
        ([_GERMANY, *_ALL_DONORS, _share("part", "whole", over="none")], _PARTS),
        (
            [
                _total("health", "germany_health"),
                _total("education", "germany_education"),
                _sum("part", "health", "education"),
                *_ALL_DONORS,
                _share("part", "whole"),
            ],
            _PARTS,
        ),
        ([*_ALL_DONORS, _share("germany_health", "whole", over="none")], _PARTS),
        (
            [
                _GERMANY,
                _sum("three", "part", "germany_water"),
                *_ALL_DONORS,
                _total("all_water", "donors_water"),
                _sum("all_three", "whole", "all_water"),
                _share("three", "all_three"),
            ],
            _WITH_WATER,
        ),
        (
            [
                _GERMANY,
                _total("all_health", "recipients_health"),
                _total("all_education", "recipients_education"),
                _sum("whole", "all_health", "all_education"),
                _share("part", "whole", over="recipient"),
            ],
            _BY_RECIPIENT,
        ),
    ],
    ids=[
        "each-side-summed",
        "pooled",
        "each-read-totalled",
        "one-series-over-a-sum",
        "three-sectors",
        "every-recipient",
    ],
)
async def test_a_share_of_two_sums_compiles_with_every_family_read_summed(
    steps: Sequence[Mapping[str, Any]], parts: Parts
) -> None:
    result = await _compile(steps, parts)

    assert result.issues == ()
    assert result.workflow is not None
    assert [step.tool.name for step in result.workflow.steps][-1] == "share_of"
    readings = {source.stat_var_reading for source in result.workflow.sources}
    assert readings == {StatVarReading.SUM}


async def test_a_side_whose_series_count_one_flow_gross_and_net_stays_refused(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Germany's health aid bound to both netting bases: its series count one flow
    twice, so no sum of them is a side. The log names the step and the check, and no
    word of the question. The question names both bases, so the refusal sends the user
    no question about them."""
    parts = copy.deepcopy(_PARTS)
    slots = parts["germany_health"]["definition"]["shape"]["slots"]
    slots["nettingBasis"] = {"set": ["Gross", "Net"]}
    parts["germany_health"]["part"]["open_axes"].append(
        open_axis("nettingBasis", summable=False, bound=True)
    )

    result = await _compile([_GERMANY, *_ALL_DONORS, _share("part", "whole")], parts)

    assert [issue.code for issue in result.issues] == [CompileIssueCode.INPUT_SHAPE_UNSUPPORTED]
    assert "cannot be summed over nettingBasis" in result.issues[0].reason
    assert "ask the user" not in result.issues[0].reason
    logged = [r.getMessage() for r in caplog.records if "shape refused" in r.getMessage()]
    assert logged == [
        "translation: input shape refused step=sum_of rule=several_measures",
    ]


async def test_a_sum_whose_sides_may_overlap_compiles_with_a_caution_on_its_card_row() -> None:
    """Education aid bound to population aid too, which the health part holds, in a set
    whose descendants the part does not state."""
    parts = copy.deepcopy(_PARTS)
    slots = parts["germany_education"]["definition"]["shape"]["slots"]
    slots["crsPurpose"] = {"set": ["CRSPurposeCode110", "CRSPurposeCode130"]}

    plan, result = await _compiled_plan([_GERMANY, *_ALL_DONORS, _share("part", "whole")], parts)

    assert result.issues == ()
    assert [(warning.code, warning.requirement_id) for warning in result.warnings] == [
        (EvidenceIssueCode.SUM_OVERLAP_UNDECIDED, "part")
    ]
    rows = card_rows(plan)
    assert [row["id"] for row in rows if "count twice" in str(row["description"])] == ["part"]


def _problems(steps: Sequence[Mapping[str, Any]], parts: Parts = _PARTS) -> tuple[Problem, ...]:
    """The problems of the draft `steps` after a read of each of `parts`; none when it
    lowers."""
    reads = [{"id": name, "op": "read", "spec": _id(held)} for name, held in parts.items()]
    try:
        lower(Draft.model_validate({"steps": [*reads, *steps]}), _readings(parts))
    except DraftError as refused:
        return refused.problems
    return ()


def _step(op: str, of: str, **fields: Any) -> dict[str, Any]:
    return {"id": "each", "op": op, "of": of, "ask": [0], **fields}


_OPEN_SUM = _sum("both", "donors_health", "donors_education")
_OF_TOTALS = [*_ALL_DONORS[:2], _sum("both", "all_health", "all_education")]


@pytest.mark.parametrize(
    ("steps", "parts", "counted"),
    [
        ([_OPEN_SUM, _step("top_n", "both", by="donor")], _PARTS, 2),
        ([_OPEN_SUM, _step("share_of_total", "both", over="donor")], _PARTS, 2),
        (
            [_OPEN_SUM, _step("share_of", "both", per="both", how="share", over="donor")],
            _PARTS,
            2,
        ),
        ([*_OF_TOTALS, _step("top_n", "both", by="donor")], _PARTS, 2),
        (
            [
                _OPEN_SUM,
                _sum("three", "both", "donors_water"),
                _step("top_n", "three", by="donor"),
            ],
            _WITH_WATER,
            3,
        ),
    ],
    ids=["ranked", "share-of-total", "share-of-itself", "totals-ranked", "three-sectors"],
)
def test_a_sum_a_later_step_takes_by_donor_asks_for_one_read_of_both(
    steps: Sequence[Mapping[str, Any]], parts: Parts, counted: int
) -> None:
    """A sum holds no donor, so the problem names what the reads count, for one measure
    to name together, and offers no total, which holds no donor either."""
    (problem,) = _problems(steps, parts)

    assert (problem.code, problem.fix) == ("sum_drops_members", ())
    donors = [held for name, held in parts.items() if name.startswith("donors")]
    readings = _readings(parts).readings
    labels = [cast(Any, readings[_id(held)].source).concept_label for held in donors]
    assert len(labels) == counted
    assert all(f'"{label}"' in problem.say for label in labels)


@pytest.mark.parametrize(
    ("steps", "codes"),
    [
        # Two reads compared or ranked apart hold every figure the question puts side by side.
        (
            [
                *_ALL_DONORS[:2],
                {"id": "gap", "op": "compare", "of": "all_health", "with": "all_education"},
            ],
            [],
        ),
        (
            [
                _step("top_n", "donors_health", by="donor"),
                {**_step("top_n", "donors_education", by="donor"), "id": "other"},
            ],
            [],
        ),
        # A total of both for a share over every donor needs no donor of it.
        ([_GERMANY, *_ALL_DONORS, _share("part", "whole")], []),
        # A sum no step takes by donor keeps the fix that totals each read.
        ([{**_OPEN_SUM, "ask": [0]}], ["side_read_whole"]),
    ],
    ids=["compared", "ranked-apart", "share-over-every-donor", "sum-alone"],
)
def test_a_draft_that_takes_no_donor_of_a_sum_is_not_asked_for_one_read(
    steps: Sequence[Mapping[str, Any]], codes: Sequence[str]
) -> None:
    assert [problem.code for problem in _problems(steps)] == codes
