"""`get_data` with a `question` (`data_mcp.get_data.question`): one call reads the data where
the answer settles on one dataset, and returns the answer where it does not."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store as set_frame_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from data_mcp.get_data import tool as get_data_tool
from data_mcp.search.digest import render
from data_mcp.search.digest_v2 import collect_v2
from testkit.clock import FakeClock
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture
from testkit.v2_contract import check_body

from ..support.get_data_tool import _call_get_data, _StubStore
from ..support.upstream_client import text_of
from .test_version_path import (
    _CV,
    _DATASET,
    _ROWS,
    _STORED_FILE,
    _VERSIONS,
    _apis,
    _facts,
    _problem,
    _stored_file,  # noqa: F401 -- imported for its autouse fixture
)

_ASK = ("POST", "/v2/search/resolve")
_QUESTION = "aid to Kenya and Uganda in 2023"
_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures-v2"


def _answer(*statuses: str) -> dict[str, Any]:
    """An answer whose parts have `statuses`, in order: a generated one, or for `candidates`
    two readings of one name."""
    if statuses == ("candidates",):
        readings = [
            {
                "dataset": {"id": spec_id, "href": f"/v2/datasets/{spec_id}"},
                "sentence": f"Aid to {place}.",
                "reason": "name_ambiguous",
            }
            for spec_id, place in (("spec_" + "1" * 32, "Congo"), ("spec_" + "2" * 32, "DR Congo"))
        ]
        part = {
            "index": 0,
            "status": "candidates",
            "sentence": '"Congo" can mean two countries.',
            "candidates": readings,
            "candidates_total": 2,
        }
        return {**_answer("definite"), "status": "candidates", "parts": [part]}
    for row in json.loads((_FIXTURES / "manifest.json").read_text())["rows"]:
        if row["status"] != "valid":
            continue
        answer = json.loads((_FIXTURES / row["v2"]).read_text())
        if [part["status"] for part in answer["parts"]] == list(statuses):
            return answer
    raise AssertionError(f"no fixture answers {statuses}")


def _definite(parts: int = 1) -> dict[str, Any]:
    """An answer of `parts` definite parts, all on `_DATASET`."""
    answer = _answer(*["definite"] * parts)
    for part in answer["parts"]:
        part["dataset"] = {"id": _DATASET, "href": f"/v2/datasets/{_DATASET}"}
    check_body("Answer", answer)
    return answer


@pytest.mark.parametrize("parts", [1, 2], ids=["one part", "two parts of one dataset"])
async def test_a_question_that_settles_on_one_dataset_is_read_in_the_same_call(parts: int) -> None:
    store = InMemoryMaterialisationStore()
    set_frame_store(store)
    answer = _definite(parts)
    apis = _apis(
        {
            _ASK: [httpx2.Response(200, json=answer)],
            ("POST", _VERSIONS): [httpx2.Response(200, json=_facts())],
            **_STORED_FILE,
        }
    )

    result = await _call_get_data(apis, _StubStore(None), {"question": _QUESTION})

    assert result.is_error is False, result.structured_content
    assert apis.routes() == ["POST /v2/search/resolve", f"POST {_VERSIONS}", f"GET {_ROWS}"]
    body = json.loads(apis.calls[0].content)
    check_body("AnswerRequest", body)
    assert body == {"question": _QUESTION}
    assert result.structured_content is not None
    assert result.structured_content["frame_ref"] == {
        "spec_id": _DATASET,
        "content_version": _CV,
    }
    assert await store.get(FrameRef(spec_id=_DATASET, content_version=_CV)) is not None
    text = text_of(result)
    assert text.startswith("Aid to Kenya and Uganda in 2023.")
    assert text.endswith(render(collect_v2(answer)))


@pytest.mark.parametrize(
    "statuses",
    [("candidates",), ("no_data",), ("definite", "definite")],
    ids=["several readings", "no data", "several measures"],
)
async def test_a_question_that_settles_on_no_one_dataset_reads_nothing(
    statuses: tuple[str, ...],
) -> None:
    answer = _answer(*statuses)
    apis = _apis({_ASK: [httpx2.Response(200, json=answer)]})

    result = await _call_get_data(apis, _StubStore(None), {"question": _QUESTION})

    assert result.is_error is False
    assert apis.routes() == ["POST /v2/search/resolve"]
    assert result.structured_content is not None
    assert len(result.structured_content["parts"]) == len(statuses)
    assert result.meta is not None
    assert result.meta[SEARCH_ANSWER_META_KEY] == answer
    assert text_of(result).startswith(render(collect_v2(answer)))


async def test_a_question_naming_no_measure_says_why_nothing_was_read() -> None:
    refusal = {"code": "catalogue_question", "action": "fix"}
    answer = {**_answer("definite"), "status": "declined", "parts": [], "refusal": refusal}
    check_body("Answer", answer)
    apis = _apis({_ASK: [httpx2.Response(200, json=answer)]})

    result = await _call_get_data(apis, _StubStore(None), {"question": "debt"})

    assert apis.routes() == ["POST /v2/search/resolve"]
    assert "catalogue_question" in text_of(result)


async def test_an_answer_that_leaves_too_little_time_names_the_dataset_to_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(get_data_tool, "_deadline_clock", clock)
    apis = _apis(
        {_ASK: [httpx2.Response(200, json=_definite())]},
        on_call=lambda: setattr(clock, "now", 161.0),
    )

    result = await _call_get_data(apis, _StubStore(None), {"question": _QUESTION})

    assert result.is_error is False
    assert apis.routes() == ["POST /v2/search/resolve"]
    assert _DATASET in text_of(result).splitlines()[-1]


async def test_a_refused_question_is_get_datas_own_refusal() -> None:
    apis = _apis({_ASK: [_problem("request_invalid", pointer="/question")]})

    result = await _call_get_data(apis, _StubStore(None), {"question": _QUESTION})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "request_invalid"
    assert "/question" in result.structured_content["message"]


@pytest.mark.parametrize("arguments", [{}, {"spec_id": _DATASET, "question": _QUESTION}])
async def test_a_call_names_one_of_a_dataset_and_a_question(arguments: dict[str, str]) -> None:
    apis = _apis({})

    result = await _call_get_data(apis, _StubStore(None), arguments)

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "request_invalid"
    assert apis.calls == []
