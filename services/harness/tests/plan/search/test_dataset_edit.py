"""Applying a `/v2` answer's ready edit: route 5 stores the dataset, route 4 describes
it, over route 4 answers dfo-apis' client scenarios record
(`tests/fixtures/answers_v2`)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.apis.edit import DatasetEdit
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from harness.plan.search.alternatives import part_alternatives
from harness.plan.search.dataset_edit import (
    APIS_UNAVAILABLE,
    DESCRIBE_NOT_DEFINITE,
    EditNotAppliedError,
    edited_answer,
)

_ANSWERS = Path(__file__).parents[2] / "fixtures" / "answers_v2"

type Serve = Callable[[Callable[[httpx2.Request], httpx2.Response]], list[httpx2.Request]]


def answer_of(name: str) -> dict[str, Any]:
    """The route 4 answer the scenario `name` records."""
    return json.loads((_ANSWERS / f"{name}_response_json.json").read_text())


def edit_and_describe(
    before: dict[str, Any], after: dict[str, Any], option_id: str
) -> tuple[dict[str, Any], Callable[[httpx2.Request], httpx2.Response]]:
    """The edit `before`'s one part offers for `option_id`, and dfo-apis answering it:
    route 5 with the dataset `after`'s one part names, route 4 with `after`."""
    option = part_alternatives(before["parts"][0]).option(option_id)
    assert option is not None and option.edit is not None
    stored = {"id": after["parts"][0]["dataset"]["id"], "kind": "base"}

    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v2/datasets":
            return httpx2.Response(201, json=stored)
        return httpx2.Response(200, json=after)

    return option.edit, answer


@pytest.fixture
async def served() -> AsyncIterator[Serve]:
    """Installs a process dfo-apis client answering by `answer`, and lists its requests."""

    def install(answer: Callable[[httpx2.Request], httpx2.Response]) -> list[httpx2.Request]:
        requests: list[httpx2.Request] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            requests.append(request)
            return answer(request)

        set_record_lookup(
            LiveApisClient(
                base_url="http://apis.test",
                transport=httpx2.MockTransport(handler),
                max_attempts=1,
            )
        )
        return requests

    yield install
    await reset_record_lookup()


async def test_the_edit_is_posted_as_the_answer_sends_it_then_described(served: Serve) -> None:
    before = answer_of("answer-definite-fetch.exchanges_0")
    after = answer_of("choose-part-by-mention.exchanges_1")
    edit, answer = edit_and_describe(before, after, "provider:inclusive")
    requests = served(answer)

    assert await edited_answer(DatasetEdit.model_validate(edit)) == after
    post, describe = requests
    assert (post.method, post.url.path, json.loads(post.content)) == ("POST", "/v2/datasets", edit)
    assert (describe.method, describe.url.path, json.loads(describe.content)) == (
        "POST",
        "/v2/search/resolve",
        {"base": after["parts"][0]["dataset"]["id"]},
    )


async def test_a_refused_edit_fails_under_its_code(served: Serve) -> None:
    before = answer_of("answer-definite-fetch.exchanges_0")
    edit, _ = edit_and_describe(before, before, "provider:inclusive")
    served(
        lambda _: httpx2.Response(
            422,
            json={"code": "requested_option_unavailable", "retryable": False},
            headers={"content-type": "application/problem+json"},
        )
    )

    with pytest.raises(EditNotAppliedError) as raised:
        await edited_answer(DatasetEdit.model_validate(edit))

    assert (raised.value.code, raised.value.retryable) == ("requested_option_unavailable", False)


async def test_a_describe_with_no_definite_part_fails(served: Serve) -> None:
    before = answer_of("answer-definite-fetch.exchanges_0")
    several = answer_of("answer-several-readings-folded.exchanges_0")
    edit, answer = edit_and_describe(before, several, "provider:inclusive")
    served(answer)

    with pytest.raises(EditNotAppliedError) as raised:
        await edited_answer(DatasetEdit.model_validate(edit))

    assert raised.value.code == DESCRIBE_NOT_DEFINITE


async def test_a_process_with_no_apis_client_applies_nothing() -> None:
    await reset_record_lookup()

    with pytest.raises(EditNotAppliedError) as raised:
        await edited_answer(DatasetEdit(base="spec_" + "1" * 32, options=["provider:inclusive"]))

    assert raised.value.code == APIS_UNAVAILABLE
