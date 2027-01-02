"""Tests for `harness.pipeline.answer_digest`: the `search` tool's digest of a `/v2`
answer, over the generated `/v2` answers data-mcp's tests hold."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from harness.cards.records.text import SearchReading, render_readings
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.contracts import NO_DATA_WARNING, UNSUPPORTED_WARNING, ResolverError
from harness.pipeline.surface.context import current_user_message
from harness.plan.search.answer import ANSWER_ENTRY_KEY
from harness.plan.search.part_reads import prices_bound
from harness.turn.slots.searches import store_search
from testkit import identity_v2

_FIXTURES = Path(__file__).parents[3] / "data-mcp/tests/fixtures-v2"


def _one_part(status: str, *, refusal: str | None = None) -> dict[str, Any]:
    """The first generated single-part answer whose part has `status`, and the
    `refusal` code when given, with a coverage window and a guide when it is definite."""
    for path in sorted(_FIXTURES.glob("*envelope.json")):
        answer = json.loads(path.read_text())
        if answer.get("status") == "declined" or len(answer["parts"]) != 1:
            continue
        (part,) = answer["parts"]
        if part["status"] != status:
            continue
        if refusal is not None and part["refusal"]["code"] != refusal:
            continue
        if status == "definite" and not (
            "from" in part.get("coverage", {}) and answer.get("guides")
        ):
            continue
        return answer
    raise AssertionError(f"no generated single-part answer has status {status!r}")


def test_a_definite_part_digests_as_its_dataset() -> None:
    answer = _one_part("definite")
    (part,) = answer["parts"]
    guide = answer["guides"][0]

    digest = answer_digest(answer, skill_descriptions={guide: "Core  ODA\nconcepts."})

    assert (digest["status"], digest["spec_id"], digest["parts"]) == (
        "definite",
        part["dataset"]["id"],
        1,
    )
    (summary,) = digest["part_digests"]
    assert summary["variable"] == part.get("question")
    assert summary["resolved"] == part["sentence"]
    assert summary["window"] == {
        "start": part["coverage"]["from"],
        "end": part["coverage"]["to"],
        "source": "coverage",
    }
    assert summary["spec_block"]["spec_id"] == part["dataset"]["id"]
    assert summary["spec_block"][ANSWER_ENTRY_KEY] == part
    assert digest["spec_block"] == summary["spec_block"]
    assert summary["candidate_blocks"] == {}
    assert {"id": guide, "description": "Core ODA concepts."} in digest["skills"]
    assert [w["code"] for w in summary["warnings"]] == [
        w["code"] for w in [*answer.get("warnings", []), *part.get("warnings", [])]
    ]
    assert [d["code"] for d in summary.get("departures", [])] == [
        d["code"] for d in part.get("departures", []) if d.get("detail")
    ]


# dfo-apis' recorded answer whose definite part serves net ODA disbursements and offers
# gross disbursements and commitments as other measures on axis `what`.
_COUNTED = Path(__file__).parents[1] / (
    "fixtures/answers_v2/search-sources-offered.exchanges_1_response_json.json"
)


def test_a_definite_part_states_the_count_it_serves_and_the_others_by_dataset() -> None:
    """A part offering other counts of its flow digests with the measure it serves as
    `counted_as` and each other count, by its dataset, as `alternatives`, which a
    reading of it offers as count chips."""
    answer = json.loads(_COUNTED.read_text())

    (summary,) = answer_digest(answer, skill_descriptions={})["part_digests"]

    assert summary["counted_as"] == "Net ODA disbursements"
    assert summary["alternatives"] == [
        {"spec_id": "spec_de4602b89c82d51412bbac1f5a3c4c97", "label": "gross disbursements"},
        {"spec_id": "spec_2883ec35016752de10d422c9774e5813", "label": "commitments"},
    ]


def test_a_candidates_part_offers_each_candidate_with_its_block() -> None:
    candidates = [
        {
            "dataset": {"id": "spec_a"},
            "sentence": "Aid to the Republic of the Congo.",
            "reason": "name_ambiguous",
        },
        {"dataset": {"id": "spec_b"}},
    ]
    said = '"Congo" matches more than one entity.'
    part = {"index": 0, "status": "candidates", "question": "aid", "sentence": said}
    answer = {"status": "candidates", "parts": [{**part, "candidates": candidates}]}

    digest = answer_digest(answer, skill_descriptions={})

    assert digest["status"] == "candidates"
    assert digest["choice_points"] == 2
    assert digest["candidates"] == [
        {
            "spec_id": "spec_a",
            "label": "Aid to the Republic of the Congo.",
            "reason": "name_ambiguous",
        },
        {"spec_id": "spec_b", "label": "spec_b"},
    ]
    (summary,) = digest["part_digests"]
    assert summary["resolved"] == said
    assert summary["spec_block"] is None
    assert [b[ANSWER_ENTRY_KEY] for b in summary["candidate_blocks"].values()] == candidates


def test_a_candidate_whose_figures_are_withheld_keeps_its_warning_to_itself() -> None:
    """The part's copy of the warning is dropped, and the candidate's reaches the stored
    reading, its rendered line and the warnings a pin of that candidate reads."""
    code = "observations_withdrawn"
    warning = {
        "code": code,
        "severity": "warn",
        "detail": "withdrawn",
        "dataset": {"id": "spec_gone"},
    }
    candidates = [
        {"dataset": {"id": "spec_gone"}, "warnings": [warning]},
        {"dataset": {"id": "spec_kept"}},
    ]
    part = {
        "index": 0,
        "status": "candidates",
        "question": "aid",
        "candidates": candidates,
        "warnings": [warning],
    }
    state: dict[str, Any] = {}

    digest = answer_digest({"status": "candidates", "parts": [part]}, skill_descriptions={})
    (summary,) = store_search(state, digest)
    (reading,) = (SearchReading.model_validate(r) for r in state["orchestrator:searches"])

    assert summary["warnings"] == []
    assert [[w["code"] for w in c.get("warnings", ())] for c in summary["candidates"]] == [
        [code],
        [],
    ]
    assert {
        spec_id: [w["code"] for w in warnings]
        for spec_id, warnings in state["orchestrator:spec_warnings"].items()
    } == {"spec_gone": [code], "spec_kept": []}
    assert [[w.code for w in reading.warnings_of(c.spec_id)] for c in reading.candidates] == [
        [code],
        [],
    ]
    assert [
        line for line in render_readings([reading], budget=2000).text.splitlines() if code in line
    ] == [f"   candidate spec_gone spec_gone; warnings: {code}"]
    # Too little room for the candidate lines, so the reading folds to its first.
    assert render_readings([reading], budget=90).text.splitlines()[1:] == [
        f'1. "aid" candidates; warnings: {code}'
    ]


def test_a_no_data_part_for_an_ask_it_could_not_read_stays_no_data() -> None:
    answer = _one_part("no_data", refusal="variable_not_resolved")

    (summary,) = answer_digest(answer, skill_descriptions={})["part_digests"]

    assert (summary["status"], summary["category"], summary["reason"]) == (
        "no_data",
        "unresolved",
        "variable_not_resolved",
    )
    assert "departures" not in summary


def test_a_no_data_part_it_read_reads_as_unsupported_with_its_reason() -> None:
    answer = _one_part("no_data", refusal="qualifier_not_bound")

    (summary,) = answer_digest(answer, skill_descriptions={})["part_digests"]

    assert (summary["status"], summary["category"], summary["reason"]) == (
        "unsupported",
        "absent",
        "qualifier_not_bound",
    )
    assert summary["warnings"][-1]["code"] == NO_DATA_WARNING


@pytest.mark.parametrize(
    ("message", "unit", "searched", "bound"),
    [
        ("in current dollars", {"prices": "current"}, True, True),
        ("since 2010", {"prices": "current"}, True, False),
        ("in constant dollars", {"prices": "current"}, True, False),
        (None, {"prices": "current"}, True, False),
        # The base year served is another than the message names, and the prices are constant.
        ("in constant 2020 dollars", {"prices": "constant", "base_year": 2023}, True, True),
        ("in 2020 dollars", {"prices": "constant", "base_year": 2023}, True, True),
        ("in current dollars", {"prices": "constant", "base_year": 2023}, True, False),
        # An edit, as a switch on a card, answers no words.
        ("since 2010", {"prices": "current"}, False, True),
    ],
)
def test_the_prices_of_a_search_are_the_questions_only_where_the_message_names_them(
    message: str | None, unit: dict[str, Any], searched: bool, bound: bool
) -> None:
    answer = _one_part("definite")
    row = {"relation": "scope", "axis": "unit", "active": True, "settled_by": "asked"}
    years = {**row, "axis": "time"}
    answer["parts"][0]["alternatives"] = [
        {**row, "params": {"unit": {"currency": "USD", **unit}}},
        years,
    ]
    token = current_user_message.set(message)
    try:
        digest = answer_digest(
            answer, skill_descriptions={}, request_parts=[{"text": "aid"}] if searched else None
        )
    finally:
        current_user_message.reset(token)

    assert prices_bound(digest["spec_block"]) is bound
    assert digest["spec_block"][ANSWER_ENTRY_KEY]["alternatives"][1] == years


@pytest.mark.parametrize("sent", [False, True], ids=["rows-of-the-re-asks", "rows-sent"])
def test_an_entity_ambiguous_part_lists_each_end_s_readings(sent: bool) -> None:
    """ "Aid from Congo to Congo": each end's words could mean either Congo, so the part
    lists two entities, one per row, each with the label and dcid of both readings, its
    words and role those the row was sent with."""
    answer = json.loads((_FIXTURES / "resolve_aid_congo_to_congo.json").read_text())
    rows = [{"text": "Congo", "role": "from"}, {"text": "Congo", "role": "to"}]
    request = [{"text": "aid", "entities": rows}] if sent else None

    (summary,) = answer_digest(answer, skill_descriptions={}, request_parts=request)["part_digests"]

    readings = [
        {"label": "Congo [DRC]", "dcid": "country/COD"},
        {"label": "Congo [Republic]", "dcid": "country/COG"},
    ]
    roles = ("from", "to") if sent else ("provider", "recipient")
    assert summary["ambiguous_entities"] == [
        {"text": "Congo", "role": role, "candidates": readings} for role in roles
    ]


def test_an_unsupported_part_warns_with_its_refusal_detail() -> None:
    answer = {
        "status": "unsupported",
        "parts": [
            {
                "index": 0,
                "status": "unsupported",
                "refusal": {"code": "out_of_scope", "action": "stop", "detail": "Not data."},
            }
        ],
    }

    digest = answer_digest(answer, skill_descriptions={})

    assert digest["status"] == "unsupported"
    assert digest["warnings"] == [
        {"code": UNSUPPORTED_WARNING, "severity": "warn", "message": "Not data."}
    ]


def test_a_declined_answer_refuses_with_its_code_and_retry_mode() -> None:
    answer = {
        "status": "declined",
        "parts": [],
        "refusal": {"code": "rate_limited", "action": "retry", "detail": "Too many asks."},
    }

    with pytest.raises(ResolverError) as raised:
        answer_digest(answer, skill_descriptions={})

    assert raised.value.refusal == {
        "code": "rate_limited",
        "message": "Too many asks.",
        "retry_mode": "retry_after_delay",
    }


def test_a_part_the_request_asked_separate_is_marked_separate_by_its_index() -> None:
    parts = [
        {"index": 0, "status": "candidates", "question": "aid", "candidates": []},
        {"index": 1, "status": "candidates", "question": "debt", "candidates": []},
    ]
    answer = {"status": "candidates", "parts": parts}
    asked = [{"variable_text": "aid"}, {"variable_text": "debt", "separate": True}]

    digest = answer_digest(answer, skill_descriptions={}, request_parts=asked)

    assert ["separate" in summary for summary in digest["part_digests"]] == [False, True]
    assert digest["part_digests"][1]["separate"] is True
    with pytest.raises(ValueError, match="asked 1 parts and answered 2"):
        answer_digest(answer, skill_descriptions={}, request_parts=asked[:1])


@pytest.mark.parametrize(
    ("window", "expected"),
    [
        (
            {"kind": "range", "from": 2015, "to": 2020},
            {"start": 2015, "end": 2020, "source": "requested"},
        ),
        ({"kind": "latest"}, {"start": 2022, "end": 2022, "source": "elected"}),
        ({"kind": "range", "from": 2015}, {"start": 2015, "end": 2022, "source": "coverage"}),
        ({"kind": "all"}, {"start": 2010, "end": 2022, "source": "coverage"}),
        (None, {"start": 2010, "end": 2022, "source": "coverage"}),
    ],
    ids=["range", "latest", "open-end", "all", "unread"],
)
def test_a_definite_parts_window_is_its_definitions_completed_from_coverage(
    window: dict[str, Any] | None, expected: dict[str, Any]
) -> None:
    part = {
        "index": 0,
        "status": "definite",
        "dataset": {"id": "spec_" + "d" * 32},
        "coverage": {"kind": "exact", "from": 2010, "to": 2022},
    }
    definitions = None if window is None else {"spec_" + "d" * 32: identity_v2.made(window=window)}

    digest = answer_digest(
        {"status": "definite", "parts": [part]}, skill_descriptions={}, definitions=definitions
    )

    assert digest["window"] == expected


@pytest.mark.parametrize(
    ("fixture", "stated", "expected"),
    [
        (
            "rank--rank-gdp-every-country-2022--recording.searches_0",
            {"roles": {}, "open_roles": ["place"]},
            [{"column": "observationAbout", "members": 210}],
        ),
        (
            "rank--rank-donor-each-year-kenya--recording.searches_0",
            {"roles": {}, "open_roles": ["provider"]},
            [{"column": "origin", "members": 143}],
        ),
        (
            "rank--rank-donor-each-year-kenya--recording.searches_0",
            {"roles": {"provider": ["country/USA"]}, "open_roles": []},
            [],
        ),
        (
            "rank--rank-donor-each-year-kenya--recording.searches_0",
            None,
            [{"column": "origin", "members": 143}],
        ),
    ],
    ids=["every-place", "every-provider", "provider-bound", "unread"],
)
def test_a_stored_definite_reading_holds_the_axes_its_part_leaves_open(
    fixture: str, stated: dict[str, Any] | None, expected: list[dict[str, Any]]
) -> None:
    """A recorded definite part, digested with its dataset's definition and stored,
    reads as open each role the definition leaves open or the part counts members on
    with nothing binding it, by the column it fills, with the members the part counts
    there; a role the definition binds is closed."""
    answer = json.loads((_FIXTURES / f"{fixture}_envelope.json").read_text())
    (part,) = answer["parts"]
    dataset = part["dataset"]["id"]
    definitions = None if stated is None else {dataset: identity_v2.made(**stated)}
    state: dict[str, Any] = {}

    store_search(state, answer_digest(answer, skill_descriptions={}, definitions=definitions))

    (stored,) = (SearchReading.model_validate(row) for row in state["orchestrator:searches"])
    assert [axis.model_dump() for axis in stored.open_axes] == expected
