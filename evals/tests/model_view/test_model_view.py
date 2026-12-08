"""The model-view instrument on hand-built results: extraction, rendering, normalisation,
references and the diff. No server."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from common.mcp.frame_line import frame_line
from common.mcp.meta_keys import (
    COMPONENT_META_KEY,
    FRAME_REF_META_KEY,
    STEPS_META_KEY,
)
from evals.model_view import extract, report
from evals.model_view.capture import Capture, failures_of
from evals.model_view.journeys import MissingReferenceError, load, parse, resolve
from evals.model_view.normalise import Placeholders
from evals.model_view.record import Call
from evals.model_view.views import HOST_RULES, block_text, claude_code_view, model_view

SPEC_A = "spec_" + "a" * 32
SPEC_B = "spec_" + "b" * 32
CV = "cv_" + "c" * 32
OTHER_CV = "cv_" + "d" * 32


def _call(tool: str, *texts: str, **fields: Any) -> Call:
    call = Call(
        journey="j",
        step=fields.pop("step", "s"),
        profile="declared",
        tool=tool,
        args={},
        content=[{"type": "text", "text": text} for text in texts],
        **fields,
    )
    found = extract.handles(call)
    call.handles = {key: value for key, (value, _) in found.items()}
    call.handle_sources = {key: source for key, (_, source) in found.items()}
    call.id_checks = extract.id_checks(call)
    return call


def test_search_ids_come_from_the_text_in_order_once() -> None:
    call = _call("search", f"1. {SPEC_B} GDP\n2. {SPEC_A} GDP\n3. {SPEC_B} again")
    assert call.handles == {"spec_id": SPEC_B, "spec_ids": [SPEC_B, SPEC_A]}
    assert all(check.in_text for check in call.id_checks)


def test_get_data_reads_the_frame_from_meta_and_checks_it_against_the_text() -> None:
    meta = {FRAME_REF_META_KEY: {"spec_id": SPEC_A, "content_version": OTHER_CV}}
    call = _call(
        "get_data", f"Frame: spec_id={SPEC_A}, content_version={CV} -- pass both.", meta=meta
    )
    assert call.handles["content_version"] == OTHER_CV
    assert call.handle_sources["content_version"] == "meta"
    checks = {check.key: check.in_text for check in call.id_checks}
    assert checks == {"spec_id": True, "content_version": False}


def test_get_data_with_an_incomplete_frame_in_meta_offers_no_frame() -> None:
    call = _call(
        "get_data",
        f"Frame: spec_id={SPEC_A}, content_version={CV} -- pass both.",
        meta={FRAME_REF_META_KEY: {"spec_id": SPEC_A}},
    )
    assert call.handles == {}


def test_get_data_reads_the_printed_frame_line_when_meta_has_none() -> None:
    call = _call("get_data", f"{frame_line(spec_id=SPEC_A, content_version=CV)}\n1 row.")
    assert call.handles["frame"] == {"spec_id": SPEC_A, "content_version": CV}
    assert call.handle_sources["frame"] == "text"
    assert all(check.in_text for check in call.id_checks)


def test_an_id_only_in_a_text_block_claude_code_drops_is_not_visible() -> None:
    meta = {FRAME_REF_META_KEY: {"spec_id": SPEC_A, "content_version": CV}}
    call = _call(
        "get_data",
        f"Frame: spec_id={SPEC_A}, content_version={CV}",
        meta=meta,
        structured_content={"rows": 1},
    )
    assert [check.in_text for check in call.id_checks] == [False, False]


_BASE_FRAME = f"Frame: spec_id={SPEC_A}, content_version={CV} -- pass both."
_NEW_META = {FRAME_REF_META_KEY: {"spec_id": SPEC_A, "content_version": CV}}


@pytest.mark.parametrize(
    ("reply", "source"),
    [
        ({"texts": [_BASE_FRAME]}, "text"),
        ({"texts": ["1 row."], "meta": _NEW_META}, "meta"),
    ],
    ids=["base-shaped", "new-shaped"],
)
def test_a_journey_hands_the_frame_from_get_data_to_run_steps_and_chart(
    reply: dict[str, Any], source: str
) -> None:
    journey = parse(
        {
            "name": "chain",
            "steps": [
                {"id": "search", "tool": "search", "args": {}},
                {"id": "data", "tool": "get_data", "args": {"spec_id": "${search.spec_id}"}},
                {
                    "id": "steps",
                    "tool": "run_steps",
                    "args": {"steps": [{"args": {"frame_ref": "${data.frame}"}}]},
                },
                {"id": "chart", "tool": "chart", "args": {"frame_ref": "${data.frame}"}},
            ],
        }
    )
    results: dict[str, dict[str, Any]] = {}
    replies = {
        "search": _call("search", f"1. {SPEC_A} GDP"),
        "data": _call("get_data", *reply["texts"], meta=reply.get("meta")),
    }
    for step in journey.steps[:2]:
        results[step.id] = replies[step.id].handles
    assert replies["data"].handle_sources["frame"] == source
    frame = {"spec_id": SPEC_A, "content_version": CV}
    assert resolve(journey.steps[1].args, results) == {"spec_id": SPEC_A}
    assert resolve(journey.steps[2].args, results)["steps"][0]["args"]["frame_ref"] == frame
    assert resolve(journey.steps[3].args, results) == {"frame_ref": frame}


def test_every_call_that_did_not_answer_under_any_profile_is_a_failure() -> None:
    calls = [
        Call(journey="j", step="a", profile="claude", tool="search", args={}, status="ok"),
        Call(journey="j", step="b", profile="claude", tool="chart", args={}, status="refused"),
        Call(
            journey="j",
            step="c",
            profile="claude",
            tool="chart",
            args={},
            status="protocol_error",
            error="-32603: boom",
        ),
        Call(
            journey="j",
            step="c",
            profile="chatgpt",
            tool="chart",
            args={},
            status="not_run",
            error="no ${b.component_id}",
        ),
    ]

    assert failures_of(calls) == [
        "j/c (claude): protocol_error: -32603: boom",
        "j/c (chatgpt): not_run: no ${b.component_id}",
    ]


def test_journeys_that_share_a_name_refuse_to_load(tmp_path: Path) -> None:
    for file in ("a", "b"):
        (tmp_path / f"{file}.json").write_text('{"name": "same", "steps": []}')

    with pytest.raises(ValueError, match="repeat a name"):
        load("a,b", directory=tmp_path)


def test_chart_reads_the_component_from_meta_and_the_token_from_its_first_line() -> None:
    call = _call(
        "chart",
        "chart: trend as line_chart; component_id=cmp_meta1234, write_token=cmw_abcdefghijklmnop.",
        meta={COMPONENT_META_KEY: {"component_id": "cmp_meta1234", "revision": 1}},
    )
    assert call.handles == {"component_id": "cmp_meta1234", "write_token": "cmw_abcdefghijklmnop"}
    assert call.handle_sources == {"component_id": "meta", "write_token": "text"}
    assert [(c.key, c.in_text) for c in call.id_checks] == [
        ("component_id", True),
        ("write_token", True),
    ]


def test_run_steps_reads_each_steps_frame_from_its_handle_in_meta() -> None:
    ops, ocv = "ops_" + "e" * 32, "ocv_" + "f" * 32
    steps = [
        {"id": "top", "handle": {"spec_id": ops, "content_version": ocv}},
        {"id": "chart", "handle": {"component_id": "cmp_fromthemeta1", "revision": 1}},
    ]
    call = _call(
        "run_steps",
        f"run_steps: 2 ok.\n- top top_n ok: rank: x · spec_id={ops}, content_version={ocv}\n"
        "- chart chart ok: chart: trend; component_id=cmp_fromthemeta1, write_token=cmw_x.",
        meta={STEPS_META_KEY: steps},
    )
    assert call.handles["frames"] == {"top": {"spec_id": ops, "content_version": ocv}}
    assert call.handles["component_id"] == "cmp_fromthemeta1"
    assert call.handles["write_token"] == "cmw_x"
    assert {check.key for check in call.id_checks} == {
        "frames.top.spec_id",
        "frames.top.content_version",
        "component_id",
        "write_token",
    }


def test_a_refusal_offers_no_handle() -> None:
    assert _call("search", f"refused {SPEC_A}", status="refused").handles == {}


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ({"type": "text", "text": "verbatim\nlines"}, "verbatim\nlines"),
        (
            {
                "type": "resource_link",
                "uri": "dfo://a",
                "name": "a.csv",
                "mimeType": "text/csv",
                "size": 12,
                "description": "Read it.",
            },
            "[resource_link name=a.csv uri=dfo://a mimeType=text/csv size=12]\nRead it.",
        ),
        (
            {"type": "image", "mimeType": "image/png", "bytes": 5, "file": "x"},
            "[image mimeType=image/png bytes=5]",
        ),
        (
            {
                "type": "resource",
                "resource": {"uri": "skill://a", "mimeType": "text/markdown", "text": "body"},
            },
            "[resource uri=skill://a mimeType=text/markdown]\nbody",
        ),
        (
            {"type": "resource", "resource": {"uri": "u", "blob": "AAAA"}},
            "[resource uri=u]\n<blob, 4 base64 chars>",
        ),
    ],
)
def test_each_block_kind_renders_as_the_model_reads_it(
    block: dict[str, Any], expected: str
) -> None:
    assert block_text(block) == expected


def test_hosts_read_a_text_only_result_alike_and_split_on_structured_content() -> None:
    plain = _call("search", "digest")
    assert {model_view(plain, rule) for rule in HOST_RULES} == {"digest"}
    both = _call("chart", "lead", structured_content={"k": 1})
    views = {rule.host: model_view(both, rule) for rule in HOST_RULES}
    assert views["claude.ai"] == "lead"
    assert views["chatgpt"].startswith("lead\n\n[structuredContent]\n")
    assert "lead" not in views["claude-code"]


_IMAGE = {"type": "image", "mimeType": "image/png", "bytes": 5}
_LINK = {"type": "resource_link", "name": "a.csv", "uri": "dfo://a", "description": "Read it."}


@pytest.mark.parametrize(
    ("content", "structured", "expected"),
    [
        (
            [{"type": "text", "text": "lead"}, _IMAGE, {"type": "text", "text": "token"}],
            {"component_id": "cmp_x", "n": [1, 2]},
            [
                "[image mimeType=image/png bytes=5]",
                "[Image: source: <saved path>]",
                '{"component_id":"cmp_x","n":[1,2]}',
            ],
        ),
        (
            [{"type": "text", "text": "digest"}, _LINK],
            None,
            ["digest", "[Resource link: a.csv] dfo://a (Read it.)"],
        ),
    ],
)
def test_claude_code_drops_text_for_structured_content_and_flattens_links(
    content: list[dict[str, Any]], structured: Any, expected: list[str]
) -> None:
    assert claude_code_view(content, structured) == expected


def test_normalisation_numbers_volatile_ids_by_first_appearance_and_keeps_spec_ids() -> None:
    placeholders = Placeholders()
    text = (
        f"cmp_zzzzzzzz9 then cmp_aaaaaaaa1 then cmp_zzzzzzzz9 {CV} {SPEC_A} at 2026-12-07T10:00:01Z\n"
        'write_token: cmw_secret123456\n{"held_until": "2027-01-01", "n": 1}'
    )
    assert placeholders.text(text) == (
        f"cmp_<1> then cmp_<2> then cmp_<1> cv_<1> {SPEC_A} at <timestamp>\n"
        'write_token: <write_token>\n{"held_until": "<held_until>", "n": 1}'
    )
    assert placeholders.data({"held_until": "x", "ids": ["cmp_aaaaaaaa1"]}) == {
        "held_until": "<held_until>",
        "ids": ["cmp_<2>"],
    }


def test_references_resolve_whole_embedded_and_indexed() -> None:
    results = {"search": {"spec_ids": [SPEC_A, SPEC_B]}, "get": {"frame": {"cv": CV}}}
    args = {
        "ids": "${search.spec_ids}",
        "one": "${search.spec_ids.1}",
        "says": "cv ${get.frame.cv}!",
        "n": 3,
    }
    assert resolve(args, results) == {
        "ids": [SPEC_A, SPEC_B],
        "one": SPEC_B,
        "says": f"cv {CV}!",
        "n": 3,
    }


@pytest.mark.parametrize(
    "reference", ["${nope.spec_id}", "${search.frame}", "${search.spec_ids.9}"]
)
def test_a_missing_reference_raises(reference: str) -> None:
    with pytest.raises(MissingReferenceError):
        resolve({"x": reference}, {"search": {"spec_ids": [SPEC_A]}})


def test_draws_chart_marks_chart_calls_and_plans_with_a_chart_step() -> None:
    journey = parse(
        {
            "name": "j",
            "steps": [
                {"id": "a", "tool": "chart", "args": {}},
                {
                    "id": "b",
                    "tool": "run_steps",
                    "args": {"steps": [{"op": "growth"}, {"op": "chart"}]},
                },
                {"id": "c", "tool": "run_steps", "args": {"steps": [{"op": "growth"}]}},
            ],
        }
    )
    assert [step.draws_chart for step in journey.steps] == [True, True, False]


def _capture(calls: list[Call]) -> Capture:
    return Capture(
        run="r",
        url="http://x",
        profiles=["declared"],
        instructions="i",
        tools=[],
        calls=calls,
        failures=[],
    )


def test_diff_shows_substance_and_ignores_volatile_ids(tmp_path: Path) -> None:
    before, after = tmp_path / "before", tmp_path / "after"
    report.write(
        _capture(
            [_call("chart", "Chart cmp_aaaaaaaa1.", step="one"), _call("search", "old", step="two")]
        ),
        before,
    )
    report.write(
        _capture(
            [
                _call("chart", "Chart cmp_bbbbbbbb2.", step="one"),
                _call("search", "new!", step="two"),
            ]
        ),
        after,
    )
    text = report.diff(before, after)
    assert "j / one" not in text
    assert "## j / two · declared" in text
    assert "-old\n+new!" in text
    assert "(+1)" in text
    assert report.diff(before, before).endswith("No model view changed.\n")


def test_index_reports_sizes_and_an_id_missing_from_the_text(tmp_path: Path) -> None:
    chart = _call(
        "chart", "lead", meta={COMPONENT_META_KEY: {"component_id": "cmp_meta1234", "revision": 1}}
    )
    report.write(_capture([chart]), tmp_path)
    index = (tmp_path / "index.md").read_text()
    assert "| j | s | declared | chart | ok | 0 | 1 | 4 |" in index
    assert "| component_id | `cmp_<1>` | meta | NO |" in index
    assert (tmp_path / "j.md").exists()


def test_a_capture_holding_a_write_token_writes_no_token_to_any_file(tmp_path: Path) -> None:
    token = "cmw_" + "s3cr3t" * 4
    chart = _call(
        "chart",
        f"chart: trend; component_id=cmp_meta1234, write_token={token}.",
        meta={COMPONENT_META_KEY: {"component_id": "cmp_meta1234", "revision": 1}},
        structured_content={"write_token": token},
    )
    later = _call("chart", "refused: ", step="again")
    later.args = {"component_id": "cmp_meta1234", "write_token": token}
    later.status, later.error = "refused", f"bad token {token}"
    assert chart.handles["write_token"] == token
    report.write(_capture([chart, later]), tmp_path)
    files = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert {path.name for path in files} >= {"run.json", "index.md", "j.md"}
    assert [path for path in files if token in path.read_text()] == []
    assert token not in json.dumps(json.loads((tmp_path / "run.json").read_text()))
