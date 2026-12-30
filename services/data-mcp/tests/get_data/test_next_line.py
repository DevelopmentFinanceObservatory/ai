"""The `Next:` line of the moves `get_data` puts in its result's `_meta`, rendered from
the moves as the result carries them, each under the verb that names it
(`common.moves.jev.start_next_line`, in `_served`). The `/mcp` parent offers the same
moves as `run_steps` operations (`harness.public_mcp.tools.steps.next_projection`).

A stored version's result carries the moves its rows allow
(`version_path.read_stored_version`)."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.materialisation.stores.holder import set_store as set_frame_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.mcp.meta_keys import MOVES_META_KEY
from common.moves import jev as jev_
from common.moves import rules as next_moves
from common.moves.jev import JevSettings, jev_settings, start_next_line
from common.moves.rules import frame_moves
from common.service.lifecycle import LIFECYCLE
from data_mcp.get_data import version_path
from data_mcp.get_data.admission import BACKGROUND_OUTCOME_KEY
from fastmcp.client.client import CallToolResult
from mcp.types import TextContent
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture
from testkit.stub_transport import StubTransport

from ..support.get_data_tool import (
    _BACKGROUND_META,
    _as_the_harness,
    _call_get_data,
)
from ..support.upstream_client import text_of
from . import test_version_path as version_routes


async def _served(result: CallToolResult, *, goal: str | None) -> CallToolResult:
    """`result` with the `Next:` line of the moves its `_meta` carries appended to its
    digest, each move under the verb that names it."""
    text = text_of(result)
    carried = frame_moves(result.meta)
    if carried is None:
        return result
    pending = await start_next_line(
        carried.offered(),
        goal=goal,
        body=text if carried.digest is None else carried.digest,
        tool="get_data",
    )
    line = await pending.line()
    if line is None:
        return result
    return replace(
        result, content=[TextContent(type="text", text=f"{text}\n\n{line}"), *result.content[1:]]
    )


# A call for the dataset as stored reads the stored version through the `/v2` version
# routes (`data_mcp.get_data.version_path`), and its two-row frame offers the moves its
# rows allow.
_VERSION_LINE = "Next: filter, write_component"


@pytest.fixture
def stored_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """dfo-apis' storage answers the version's Parquet file at its signed URL, and the
    frame store is a fresh one."""
    monkeypatch.setattr(
        version_path,
        "storage_transport",
        StubTransport(
            lambda request: (
                httpx2.Response(200, content=version_routes._PARQUET)
                if str(request.url) == version_routes._SIGNED_URL
                else httpx2.Response(404)
            ),
            apis=None,
        ),
    )
    set_frame_store(InMemoryMaterialisationStore())


async def _get_version(
    facts: Mapping[str, Any] | None = None, **arguments: object
) -> CallToolResult:
    """`get_data` with no scope, reading the stored version of `facts`."""
    apis = version_routes._apis(
        {
            ("POST", version_routes._VERSIONS): [
                httpx2.Response(200, json=dict(facts or version_routes._facts()))
            ],
            **version_routes._STORED_FILE,
        }
    )
    result = await _call_get_data(apis, {"spec_id": version_routes._DATASET, **arguments})
    assert result.is_error is False, result.structured_content
    LIFECYCLE.open()
    goal = arguments.get("goal")
    return await _served(result, goal=goal if isinstance(goal, str) else None)


@pytest.mark.usefixtures("stored_version")
async def test_an_unscoped_digest_ends_with_the_tier_one_line_of_its_version() -> None:
    result = await _get_version()

    assert text_of(result).endswith("\n\n" + _VERSION_LINE)
    carried = frame_moves(result.meta)
    assert carried is not None
    assert (
        carried.frame_ref.model_dump(mode="json") == (result.structured_content or {})["frame_ref"]
    )


@pytest.mark.usefixtures("stored_version")
async def test_a_one_row_version_gets_no_line() -> None:
    facts = version_routes._facts()
    facts["coverage"] = {**facts["coverage"], "rows": 1}

    assert "Next: " not in text_of(await _get_version(facts))


@pytest.mark.usefixtures("stored_version")
@pytest.mark.parametrize("blank", ["", "   "])
async def test_a_blank_goal_on_a_version_gives_what_an_absent_goal_does(blank: str) -> None:
    absent = await _get_version()
    blanked = await _get_version(goal=blank)

    assert text_of(blanked) == text_of(absent)
    assert blanked.structured_content == absent.structured_content


@pytest.mark.usefixtures("stored_version")
async def test_a_goal_on_a_version_reaches_jev_and_appears_nowhere_in_the_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    goal = "which donor-xyzzy gave the most"
    questions: list[dict[str, Any]] = []

    def jev(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        questions.append(body)
        return httpx2.Response(
            200,
            json={
                "answers": {
                    verb: {"noul": 0.9 if verb == "write_component" else 0.1}
                    for verb in body["questions"]
                }
            },
        )

    client = httpx2.AsyncClient(transport=StubTransport(jev, apis=None))

    async def shared() -> httpx2.AsyncClient:
        return client

    monkeypatch.setattr(jev_, "_shared_client", shared)
    jev_.jev_settings.set(JevSettings(dfo_jev_api_key="test-key"))
    plain = await _get_version()
    asked = await _get_version(goal=goal)

    assert len(questions) == 1
    assert questions[0]["state"]["user_question"] == goal
    assert goal not in text_of(asked)
    assert goal not in json.dumps(asked.structured_content)
    body, line = text_of(asked).rsplit("\n\n", 1)
    assert body == text_of(plain).rsplit("\n\n", 1)[0]
    assert line == "Next: write_component, filter"
    assert asked.structured_content == plain.structured_content


@pytest.mark.usefixtures("stored_version")
async def test_a_fault_building_a_versions_line_leaves_the_call_answering_without_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    plain = await _get_version()

    def broken(_facts: object) -> None:
        raise TypeError("facts")

    monkeypatch.setattr(version_path, "moves_meta", broken)
    with caplog.at_level(logging.WARNING, logger=version_path.logger.name):
        faulted = await _get_version()

    assert text_of(faulted) == text_of(plain).rsplit("\n\n", 1)[0]
    assert faulted.structured_content == plain.structured_content
    assert MOVES_META_KEY not in (faulted.meta or {})
    warnings = [r for r in caplog.records if r.getMessage() == version_path.NEXT_LINE_FAILED]
    assert len(warnings) == 1 and warnings[0].levelno == logging.WARNING


@pytest.mark.usefixtures("stored_version")
async def test_a_background_call_carries_no_moves(caplog: pytest.LogCaptureFixture) -> None:
    apis = version_routes._apis(
        {("POST", version_routes._VERSIONS): [httpx2.Response(200, json=version_routes._facts())]}
    )

    with caplog.at_level(logging.INFO), _as_the_harness():
        result = await _call_get_data(
            apis,
            {"spec_id": version_routes._DATASET, "goal": "x"},
            meta=_BACKGROUND_META,
        )

    assert (result.structured_content or {}).get(BACKGROUND_OUTCOME_KEY) == "minted"
    assert MOVES_META_KEY not in (result.meta or {})
    assert not [r for r in caplog.records if r.getMessage() == next_moves.NEXT_LINE_LOG]


def test_a_dotenv_jev_key_reaches_no_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text("DFO_JEV_API_KEY=live-key\n")
    monkeypatch.chdir(tmp_path)
    jev_settings.set(None)

    assert jev_settings().dfo_jev_api_key is None
