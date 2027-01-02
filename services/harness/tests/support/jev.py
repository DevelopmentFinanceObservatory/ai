"""Jev answered in process, for the tests of what a turn asks it."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx2
import pytest
from common.moves import jev as jev_
from common.moves.jev import JevSettings

type Answer = Callable[[httpx2.Request], httpx2.Response | Awaitable[httpx2.Response]]


@pytest.fixture
def jev(monkeypatch: pytest.MonkeyPatch) -> Callable[[Answer], list[dict[str, Any]]]:
    """Called with a function, set a Jev key, answer Jev's calls with it, and return
    the bodies Jev was sent."""

    def answering(answer: Answer) -> list[dict[str, Any]]:
        jev_.jev_settings.set(JevSettings(dfo_jev_api_key="k"))
        bodies: list[dict[str, Any]] = []

        async def handle(request: httpx2.Request) -> httpx2.Response:
            bodies.append(json.loads(request.content))
            answered = answer(request)
            return answered if isinstance(answered, httpx2.Response) else await answered

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))

        async def shared() -> httpx2.AsyncClient:
            return client

        monkeypatch.setattr(jev_, "_shared_client", shared)
        return bodies

    return answering


def title_scores(**scores: float) -> Answer:
    """Jev answering each question about a session's title with its score in
    `scores`, by default those of a fit question that has moved to a new topic and
    of a good title. The score of a fork's earlier question ends in its field's
    name. Any other request fails."""
    given = {"hostile": 0.0, "chat": 0.0, "order": 0.0, "moved": 1.0, "measure": 1.0}
    given |= {"hostile_title": 0.0, "names_topic": 1.0, "invented": 0.0, **scores}

    def answer(request: httpx2.Request) -> httpx2.Response:
        asked = json.loads(request.content)["questions"]
        known = {q: given.get(q, 0.0) for q in asked if q in given or "_earlier_query_" in q}
        if asked.keys() != known.keys():
            return httpx2.Response(500, request=request)
        return httpx2.Response(
            200, json={"answers": {q: {"noul": score} for q, score in known.items()}}
        )

    return answer


def is_about_the_title(body: dict[str, Any]) -> bool:
    """Whether a request Jev was sent is one of the title's."""
    return bool({"hostile", "moved", "hostile_title"} & body["questions"].keys())
