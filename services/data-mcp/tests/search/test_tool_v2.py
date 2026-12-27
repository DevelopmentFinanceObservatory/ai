"""The `search` tool: the `/v2` answer route's body, its transport and refusals, and the
digest it renders from generated `/v2` answers.

The fixture manifest and equality register identify the packaged dfo-apis
`/v2` contract by the hash of its exact bytes.
"""

from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from pathlib import Path
from typing import Any

import httpx2
import pytest
import yaml
from common.mcp.meta_keys import (
    SEARCH_ANSWER_META_KEY,
    SEARCH_CONTEXT_META_KEY,
    SEARCH_SKILL_DESCRIPTIONS_META_KEY,
    SEARCH_YEARS_ASKED_META_KEY,
)
from common.service.settings import Readers
from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error, to_tool_result
from data_mcp.search import answer_route
from data_mcp.search.answer_route import (
    ENTITY_MEMBERS,
    PART_MEMBERS,
    ROLE_WORDS,
    SOURCE_MEMBERS,
    UnstatableArgumentError,
    argument_pointer_of,
    to_answer_request,
)
from data_mcp.search.digest import render
from data_mcp.search.digest_v2 import collect_v2
from data_mcp.search.tool import (
    SearchContext,
    SearchEntity,
    SearchPart,
    SearchSource,
)
from data_mcp.server import mcp
from data_mcp.settings import Settings, settings
from data_mcp.skills.client import SkillReadRefused
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.errors import UpstreamError
from fastmcp import Client
from fastmcp.client.client import CallToolResult
from jsonschema import Draft202012Validator
from testkit.stub_transport import off_contract
from testkit.v2_contract import problem, problem_response

from ..support.upstream_client import Handler, _client, _settings, text_of

_TESTS = Path(__file__).resolve().parents[1]
_FIXTURES = _TESTS / "fixtures-v2"
_CONTRACT = json.loads((_TESTS / "contract-v2" / "openapi.json").read_text())
_MANIFEST = json.loads((_FIXTURES / "manifest.json").read_text())
_ANSWER_REQUEST = Draft202012Validator({**_CONTRACT, "$ref": "#/components/schemas/AnswerRequest"})
_READERS = Readers(native=True)


def _valid_answer_names() -> list[str]:
    """One generated answer per shape: answer status, part statuses, and whether it names
    guides."""
    by_shape: dict[tuple[Any, ...], str] = {}
    for row in _MANIFEST["rows"]:
        if row["status"] != "valid":
            continue
        answer = json.loads((_FIXTURES / row["v2"]).read_text())
        shape = (
            answer.get("status"),
            tuple(part["status"] for part in answer["parts"]),
            bool(answer.get("guides")),
        )
        by_shape.setdefault(shape, row["v2"])
    return sorted(by_shape.values())


async def _call(
    handler: Handler, parts: list[dict[str, Any]], *, meta: dict[str, Any] | None = None
) -> CallToolResult:
    settings.set(Settings(api_readers=_READERS, live_refresh_principal="offline-refresh"))
    async with _client(
        handler, settings=_settings(api_readers=_READERS, live_refresh_principal="offline-refresh")
    ) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            return await client.call_tool(
                "search", {"parts": parts}, meta=meta, raise_on_error=False
            )


def _answering(answer: dict[str, Any]) -> tuple[list[httpx2.Request], Handler]:
    """Route 4 answers `answer`; native Skills uses the packaged guides."""
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if request.url.path == "/v2/search/resolve":
            return httpx2.Response(200, json=answer)
        raise AssertionError(f"unexpected upstream request: {request.method} {request.url.path}")

    return seen, handler


def test_the_current_contract_and_fixture_validation_register_have_the_same_digest() -> None:
    packaged = (_TESTS / "contract-v2" / "openapi.json").read_bytes()
    register = json.loads((_FIXTURES / "equality.json").read_text())
    assert hashlib.sha256(packaged).hexdigest() == _MANIFEST["contract_sha256"]
    assert register["contract_sha256"] == _MANIFEST["contract_sha256"]


@pytest.mark.parametrize("name", _valid_answer_names())
async def test_the_tool_posts_a_contract_body_and_renders_the_digest_of_the_answer(
    name: str,
) -> None:
    answer = json.loads((_FIXTURES / name).read_text())
    seen, handler = _answering(answer)
    parts = [
        {
            "variable": "aid",
            "entities": [{"text": "Kenya", "role": "to"}, {"text": "France", "role": "donor"}],
            "time": "since 2010",
        }
    ]

    result = await _call(handler, parts)

    posts = [r for r in seen if r.url.path == "/v2/search/resolve"]
    assert len(posts) == 1
    body = json.loads(posts[0].content)
    assert list(_ANSWER_REQUEST.iter_errors(body)) == []
    assert body == {
        "parts": [
            {
                "text": "aid",
                "entities": [
                    {"text": "Kenya", "role": "recipient"},
                    {"text": "France", "role": "provider"},
                ],
                "time": "since 2010",
            }
        ]
    }
    assert posts[0].headers["accept"] == "application/json"
    assert len(seen) == 1
    assert result.is_error is False
    guides = files("data_mcp.skills").joinpath("guides")
    descriptions = {
        guide: yaml.safe_load(guides.joinpath(guide, "SKILL.md").read_text().split("---", 2)[1])[
            "description"
        ]
        for guide in (answer.get("guides") or [])
        if guides.joinpath(guide, "SKILL.md").is_file()
    }
    # "since 2010" is an open range, so the digest names the served years.
    assert text_of(result) == render(collect_v2(answer, years_asked=[False]))
    assert result.meta is not None
    assert result.meta[SEARCH_ANSWER_META_KEY] == answer
    assert result.structured_content is not None
    assert [p["status"] for p in result.structured_content["parts"]] == [
        p["status"] for p in answer["parts"]
    ]
    assert result.meta.get(SEARCH_SKILL_DESCRIPTIONS_META_KEY) == (descriptions or None)
    if answer.get("guides"):
        # The digest lists the ids and never the descriptions.
        shown = [g for p in answer["parts"] for g in p.get("guides") or []]
        assert not shown or shown[0] in text_of(result).rsplit("Methodology guides: ", 1)[-1]
        assert all(description not in text_of(result) for description in descriptions.values())


async def test_a_guide_list_refusal_keeps_the_guide_id_in_the_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = json.loads((_FIXTURES / _valid_answer_names()[0]).read_text())
    answer["guides"] = ["oda-concepts"]
    answer["parts"][0]["guides"] = ["oda-concepts"]
    seen, handler = _answering(answer)

    async def unavailable() -> None:
        raise SkillReadRefused(ToolRefusal.capability_unavailable(detail="guide list unavailable"))

    monkeypatch.setattr(answer_route, "fetch_skill_list", unavailable)
    result = await _call(handler, [{"variable": "aid"}])

    assert not result.is_error
    assert text_of(result).endswith("Methodology guides: oda-concepts")
    assert SEARCH_SKILL_DESCRIPTIONS_META_KEY not in (result.meta or {})
    assert [request.url.path for request in seen] == ["/v2/search/resolve"]


_EVERY_FIELD = SearchPart(
    variable="debt service",
    entities=[
        SearchEntity(text="Congo", role="lender", name="Republic of the Congo"),
        SearchEntity(text="Kenya", role="Borrower", dcid="country/KEN"),
        SearchEntity(text="Africa", members=True),
    ],
    time="2015 to 2020",
    unit="constant 2015 US dollars",
    open_roles=["creditor"],
    sources=[
        SearchSource(text="IDS", ref="dc/s/WorldBankIDS"),
        SearchSource(text="CRS", exclude=True),
    ],
    source_code="DT.TDS.DEGG.CD",
    separate=True,
)


def test_every_search_part_field_reaches_its_v2_member() -> None:
    body = to_answer_request([_EVERY_FIELD, SearchPart(variable="aid")])

    assert list(_ANSWER_REQUEST.iter_errors(body)) == []
    assert body == {
        "parts": [
            {
                "text": "debt service",
                "entities": [
                    {"text": "Congo", "role": "creditor", "name": "Republic of the Congo"},
                    {"text": "Kenya", "role": "debtor", "node": "country/KEN"},
                    {"text": "Africa", "members": True},
                ],
                "time": "2015 to 2020",
                "unit": "constant 2015 US dollars",
                "open_roles": ["creditor"],
                "sources": [
                    {"text": "IDS", "node": "dc/s/WorldBankIDS"},
                    {"text": "CRS", "exclude": True},
                ],
                "code": "DT.TDS.DEGG.CD",
                "separate": True,
            },
            {"text": "aid"},
        ]
    }


def test_every_tool_field_has_a_member_table_row() -> None:
    assert set(SearchPart.model_fields) == set(PART_MEMBERS)
    assert set(SearchEntity.model_fields) == set(ENTITY_MEMBERS)
    assert set(SearchSource.model_fields) == set(SOURCE_MEMBERS)


@pytest.mark.parametrize("word", sorted(ROLE_WORDS))
def test_every_role_word_states_a_contract_role(word: str) -> None:
    body = to_answer_request(
        [SearchPart(variable="aid", entities=[SearchEntity(text="Kenya", role=word)])]
    )

    assert list(_ANSWER_REQUEST.iter_errors(body)) == []


@pytest.mark.parametrize(
    ("words", "roles"),
    [
        (["Creditor", "borrower"], ["creditor", "debtor"]),
        (["donor", "destination"], ["provider", "recipient"]),
        (["origin", "lender"], ["provider"]),
        (["debtor", "recipient"], ["debtor"]),
    ],
)
def test_an_open_role_states_its_v2_role_once_for_each_flow_side(
    words: list[str], roles: list[str]
) -> None:
    body = to_answer_request([SearchPart(variable="aid", open_roles=words)])

    assert body["parts"][0]["open_roles"] == roles
    assert list(_ANSWER_REQUEST.iter_errors(body)) == []


def test_an_open_role_word_with_no_flow_side_refuses() -> None:
    with pytest.raises(UnstatableArgumentError) as refused:
        to_answer_request([SearchPart(variable="aid", open_roles=["sector"])])

    assert refused.value.pointer == "/parts/0/open_roles/0"


def test_a_field_with_no_member_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(answer_route, "PART_MEMBERS", {"variable": "text"})

    with pytest.raises(UnstatableArgumentError) as refused:
        to_answer_request([SearchPart(variable="aid", time="2020")])

    assert refused.value.pointer == "/parts/0/time"


_DEFINITE = {
    "release": "8a40550636415936e5f8fa142a210a3c56c2eec6893ecb5cc96e60614b1fe43b",
    "question": "aid",
    "status": "definite",
    "as_of": "2026-12-15",
    "parts": [
        {
            "index": 0,
            "status": "definite",
            "question": "aid",
            "dataset": {"id": "spec_" + "1" * 32, "href": "/v2/datasets/spec_" + "1" * 32},
            "sentence": "Aid to Kenya.",
            "coverage": {"kind": "exact", "from": 2000, "to": 2023},
        }
    ],
}


async def test_a_role_word_with_no_v2_role_goes_without_a_role_and_warns_as_v1_does() -> None:
    seen, handler = _answering(_DEFINITE)

    result = await _call(
        handler, [{"variable": "aid", "entities": [{"text": "Kenya", "role": "via"}]}]
    )

    body = json.loads(next(r for r in seen if r.url.path == "/v2/search/resolve").content)
    assert body == {"parts": [{"text": "aid", "entities": [{"text": "Kenya"}]}]}
    assert result.is_error is False
    assert "'via'" in text_of(result)
    assert result.structured_content is not None
    (warning,) = result.structured_content["parts"][0]["warnings"]
    assert warning["code"] == "role_text_not_recognised"
    assert result.meta is not None
    answered = result.meta[SEARCH_ANSWER_META_KEY]["parts"][0]["warnings"]
    assert [w["code"] for w in answered] == ["role_text_not_recognised"]


@pytest.mark.parametrize(
    ("time", "names_years"),
    [(None, True), ("2000 to 2023", False), ("since 2000", True), ("latest", True)],
)
async def test_the_digest_names_the_served_years_unless_the_call_sent_a_closed_range(
    time: str | None, names_years: bool
) -> None:
    _, handler = _answering(_DEFINITE)
    part: dict[str, Any] = {"variable": "aid"}
    if time is not None:
        part["time"] = time

    result = await _call(handler, [part])

    assert ("data for 2000 to 2023" in text_of(result)) is names_years
    assert result.meta is not None
    assert result.meta[SEARCH_YEARS_ASKED_META_KEY] == [not names_years]


async def test_the_listed_description_words_the_v2_answer() -> None:
    async with Client(mcp) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
    description = tools["search"].description
    assert description is not None
    listed = " ".join(description.split())

    assert "candidates part" in listed
    assert "data for 2000 to 2023" in listed
    assert "ask the user which one is meant" in listed


_CARRIED_SECTOR = {
    "axis": "sector",
    "option_id": "sector:120",
    "provenance": "carried",
    "concept": "health",
    "origin": {"kind": "choice", "choice_id": "spec_6176d83382fca6c596e00cb242a06803:sector"},
}


@pytest.mark.parametrize(("setting", "sent"), [(None, True), ("false", False)])
async def test_the_conversation_context_goes_as_the_context_member(
    monkeypatch: pytest.MonkeyPatch, setting: str | None, sent: bool
) -> None:
    """Unset, `search_sends_conversation_context` posts the context the call's `_meta`
    carries as the route's `context`; off, the body carries the parts alone."""
    if setting is None:
        monkeypatch.delenv("SEARCH_SENDS_CONVERSATION_CONTEXT", raising=False)
    else:
        monkeypatch.setenv("SEARCH_SENDS_CONVERSATION_CONTEXT", setting)
    answer = json.loads((_FIXTURES / _valid_answer_names()[0]).read_text())
    seen, handler = _answering(answer)
    context = {"user_message": "now Ghana", "carried_entries": [_CARRIED_SECTOR]}

    result = await _call(handler, [{"variable": "aid"}], meta={SEARCH_CONTEXT_META_KEY: context})

    assert result.is_error is False
    body = json.loads(next(r for r in seen if r.url.path == "/v2/search/resolve").content)
    assert body == {"parts": [{"text": "aid"}], **({"context": context} if sent else {})}


def test_the_context_member_keeps_the_newest_entries_and_the_end_of_the_message() -> None:
    entries = [
        {**_CARRIED_SECTOR, "origin": {"kind": "choice", "choice_id": f"choice-{n}"}}
        for n in range(20)
    ]
    context = SearchContext.model_validate(
        {"user_message": "a" * 10 + "b" * 4000, "carried_entries": entries}
    )

    body = to_answer_request([SearchPart(variable="aid")], context=context)

    assert body["context"] == {"user_message": "b" * 4000, "carried_entries": entries[-16:]}


def test_an_empty_context_sends_no_context_member() -> None:
    body = to_answer_request([SearchPart(variable="aid")], context=SearchContext())

    assert body == {"parts": [{"text": "aid"}]}


async def test_a_context_that_is_not_a_search_context_refuses_without_asking() -> None:
    seen, handler = _answering({"parts": []})

    result = await _call(
        handler,
        [{"variable": "aid"}],
        meta={SEARCH_CONTEXT_META_KEY: {"carried_entries": ["sector:120"]}},
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "request_invalid"
    assert not any(r.url.path == "/v2/search/resolve" for r in seen)


@pytest.mark.parametrize(
    ("status", "code", "action", "retryable", "extra"),
    [
        (400, "request_invalid", "fix", False, {"pointer": "/parts/0/code"}),
        (429, "rate_limited", "retry", True, {"retry_after": 7}),
        (503, "upstream_unavailable", "retry", True, {}),
        (503, "model_unavailable", "retry", True, {}),
        (403, "forbidden", "stop", False, {}),
    ],
)
async def test_a_problem_refuses_as_the_v1_path_refuses_the_same_code(
    status: int,
    code: str,
    action: str,
    retryable: bool,
    extra: dict[str, Any],
) -> None:
    """The v1 side is the refusal `from_upstream_error` gives the v1 problem of the same
    code, status and `retryable`, as the v1 door's client read it."""
    v2_problem = problem(code, detail="because", **extra)
    assert (v2_problem["status"], v2_problem["action"]) == (status, action)
    retry_after = extra.get("retry_after")
    v1_problem = UpstreamError(
        status=status,
        code=code,
        detail="because",
        retryable=retryable,
        retry_after_s=float(retry_after) if retry_after is not None else None,
    )

    def v2(_request: httpx2.Request) -> httpx2.Response:
        return problem_response(code, detail="because", **extra)

    v2_result = await _call(v2, [{"variable": "aid", "source_code": "X"}])

    assert v2_result.is_error is True
    left = v2_result.structured_content
    right = to_tool_result(from_upstream_error(v1_problem, tool="search")).structured_content
    assert left is not None
    assert right is not None
    kept = ("code", "retry_mode", "upstream_code", "retry_after_s")
    assert {k: left.get(k) for k in kept} == {k: right.get(k) for k in kept}
    if "pointer" in extra:
        assert "/parts/0/source_code" in json.dumps(left)


@pytest.mark.parametrize(
    ("pointer", "argument"),
    [
        ("/parts/0/text", "/parts/0/variable"),
        ("/parts/2/code", "/parts/2/source_code"),
        ("/parts/0/entities/1/node", "/parts/0/entities/1/dcid"),
        ("/parts/0/sources/0/node", "/parts/0/sources/0/ref"),
        ("/parts/0/entities/1/role", "/parts/0/entities/1/role"),
        ("/question", "/question"),
    ],
)
def test_a_body_pointer_names_the_tool_argument(pointer: str, argument: str) -> None:
    assert argument_pointer_of(pointer) == argument


def test_a_refused_part_structures_no_departures_and_only_its_refusal_warnings() -> None:
    answer = {
        "status": "unsupported",
        "parts": [
            {
                "status": "unsupported",
                "question": "aid",
                "departures": [{"code": "year_unavailable", "detail": "no 2030"}],
                "warnings": [
                    {"code": "role_text_not_recognised", "detail": "role unknown"},
                    {"code": "empty_result", "detail": "a near reading"},
                ],
            }
        ],
    }

    (part,) = answer_route.structured_answer(answer)["parts"]

    assert "departures" not in part
    assert [w["code"] for w in part["warnings"]] == ["role_text_not_recognised"]


@pytest.mark.parametrize(
    ("reason", "asks"), [("name_ambiguous", True), ("nominated", False), (None, False)]
)
def test_a_menu_of_the_meanings_of_a_name_says_a_person_chooses(
    reason: str | None, asks: bool
) -> None:
    said = '"democracy" can mean three sectors.'
    candidates = [
        {"dataset": {"id": spec_id}, "sentence": spec_id, "reason": reason}
        for spec_id in ("spec_a", "spec_b")
    ]
    part = {"index": 0, "status": "candidates", "sentence": said, "candidates": candidates}
    answer = {"status": "candidates", "parts": [part]}

    (entry,) = answer_route.structured_answer(answer)["parts"]

    assert (said in entry.get("choice", "")) is asks
    assert (said in render(collect_v2(answer))) is asks


def test_a_candidate_whose_figures_are_withheld_structures_its_own_warning() -> None:
    warning = {
        "code": "observations_withdrawn",
        "detail": "withdrawn",
        "dataset": {"id": "spec_gone"},
    }
    candidates = [{"dataset": {"id": "spec_gone"}}, {"dataset": {"id": "spec_kept"}}]
    part = {"status": "candidates", "candidates": candidates, "warnings": [warning]}

    (entry,) = answer_route.structured_answer({"status": "candidates", "parts": [part]})["parts"]

    assert [spec.get("warnings") for spec in entry["specs"]] == [
        [{"code": "observations_withdrawn", "message": "withdrawn"}],
        None,
    ]
    assert "warnings" not in entry


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (404, problem("not_found")),
        (404, {"detail": "Not Found"}),
    ],
    ids=["v2_not_found", "bare_404"],
)
async def test_an_unmounted_answer_route_refuses_naming_the_setting_and_no_retry(
    status: int, body: dict[str, Any]
) -> None:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        return off_contract(
            httpx2.Response(status, json=body), reason="an unmounted route group answers 404"
        )

    result = await _call(handler, [{"variable": "aid"}])

    assert result.is_error is True
    refusal = result.structured_content
    assert refusal is not None
    assert (refusal["code"], refusal["retry_mode"]) == ("capability_unavailable", "do_not_retry")
    assert "DFO_V2_MOUNT_SEARCH" in json.dumps(refusal)


async def test_an_unknown_base_dataset_is_not_read_as_an_unmounted_route() -> None:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        return problem_response("dataset_unknown")

    result = await _call(handler, [{"variable": "aid"}])

    assert result.is_error is True
    refusal = result.structured_content
    assert refusal is not None
    assert "DFO_V2_MOUNT_SEARCH" not in json.dumps(refusal)
