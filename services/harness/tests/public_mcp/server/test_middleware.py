"""`harness.public_mcp.server.middleware.shape_result`: the `_meta` keys a public parent
keeps on a child's result."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.mcp.frame_line import frame_line
from common.mcp.meta_keys import (
    DECLARED,
    EXPORT_META_KEY,
    HOST_KEYS,
    MOVES_META_KEY,
    REFUSAL_META_KEY,
    SEARCH_ANSWER_META_KEY,
    Audience,
)
from data_mcp.export.tool import download_data
from data_mcp.get_data.question import unread_answer
from data_mcp.get_data.version_path import RegisteredFrame, version_result
from data_mcp.search.answer_route import answer_result
from data_mcp.search.digest import SOURCES_POINTER, render
from data_mcp.search.digest_v2 import collect_v2
from data_mcp.search.tool import SearchPart
from data_mcp.server import mcp as data_mcp
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from fastmcp.tools.base import ToolResult
from harness.public_mcp.catalogue import MAYBE_STORED
from harness.public_mcp.server.admission import CallLimit
from harness.public_mcp.server.middleware import PUBLIC_SOURCES_POINTER, shape_result
from mcp.types import TextContent
from testkit.stub_transport import StubTransport
from testkit.v2_contract import version_facts

_REQUEST_KEYS = sorted(key for key, audience in DECLARED.items() if audience is Audience.REQUEST)


def _child_result(meta: dict[str, object], *, is_error: bool = False) -> ToolResult:
    return ToolResult(
        content=[TextContent(type="text", text="digest")], meta=meta, is_error=is_error
    )


@pytest.mark.parametrize("is_error", [False, True], ids=["success", "refusal"])
def test_a_result_keeps_its_host_keys_and_drops_request_only_and_unknown_ones(
    is_error: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """Every key whose audience is the host survives, and a request-only key and an
    undeclared key a child returned are dropped, the undeclared one logged once."""
    unknown = f"org.example/{uuid.uuid4().hex}"
    host = {key: {"from": key} for key in HOST_KEYS}
    child = _child_result(
        {**host, **dict.fromkeys(_REQUEST_KEYS, "sent"), unknown: 1}, is_error=is_error
    )

    with caplog.at_level(logging.WARNING, logger="harness.combined_mcp"):
        first = shape_result(child, tool=None)
        again = shape_result(child, tool=None)

    assert _REQUEST_KEYS
    for shaped in (first, again):
        assert shaped.meta is not None
        assert {key: shaped.meta[key] for key in HOST_KEYS} == host
        assert set(shaped.meta) == set(HOST_KEYS)
    assert [record.getMessage() for record in caplog.records if unknown in record.getMessage()] == [
        f"dropped an undeclared _meta key from a child's result: {unknown}"
    ]


@pytest.mark.parametrize(("tool", "noted"), [("chart", True), ("search", False)])
async def test_only_a_chart_stopped_at_the_call_limit_may_already_be_stored(
    tool: str, noted: bool
) -> None:
    """The limit can stop a chart after it sent its write, and no other tool writes one."""

    async def stalled(_: Any) -> ToolResult:
        await asyncio.Event().wait()
        raise AssertionError("the event is never set")

    context: Any = SimpleNamespace(message=SimpleNamespace(name=tool))
    stopped = await CallLimit(limit_s=0.01).on_call_tool(context, stalled)

    [block] = stopped.content
    assert isinstance(block, TextContent)
    assert (MAYBE_STORED in block.text) is noted


def test_the_moves_pass_to_the_next_line() -> None:
    """The moves, a harness key, pass `shape_result`, since `NextLine`, outside it, reads
    them for the `Next:` line and drops them."""
    shaped = shape_result(_child_result({MOVES_META_KEY: {"moves": []}}), tool=None)

    assert shaped.meta == {MOVES_META_KEY: {"moves": []}}


# A `/v2` answer whose one part found no data and offers nothing nearby, so its block
# ends with the sources pointer, and which names a guide.
_NO_DATA_ANSWER = {
    "status": "no_data",
    "parts": [
        {"status": "no_data", "question": "number of lighthouses", "guides": ["oda-concepts"]}
    ],
    "guides": ["oda-concepts"],
}


async def test_a_v2_search_digest_points_at_describe_on_mcp() -> None:
    """`search` read through the `/v2` answer route renders its digest again from the
    answer, its guides by id, with the pointer at `describe` in place of data-mcp's
    pointer at `sources`."""
    descriptions = {"oda-concepts": "Core ODA concepts.", "unnamed": "Not in the answer."}
    child = answer_result(_NO_DATA_ANSWER, descriptions=descriptions)

    shaped = shape_result(child, tool=await data_mcp.get_tool("search"))

    (block,) = shaped.content
    assert isinstance(block, TextContent)
    assert SOURCES_POINTER in child.content[0].text  # type: ignore[union-attr]
    expected = collect_v2(_NO_DATA_ANSWER)
    assert block.text == render(expected, sources_pointer=PUBLIC_SOURCES_POINTER)
    assert PUBLIC_SOURCES_POINTER in block.text
    assert block.text.endswith("Methodology guides: oda-concepts")
    assert shaped.meta is None or SEARCH_ANSWER_META_KEY not in shaped.meta


async def test_an_unread_question_points_at_describe_on_mcp() -> None:
    """The answer `get_data` returns for a question it read no data for renders again as
    `search`'s does, and keeps the line naming the call that follows."""
    child = unread_answer(_NO_DATA_ANSWER)

    shaped = shape_result(child, tool=await data_mcp.get_tool("get_data"))

    (block,) = shaped.content
    assert isinstance(block, TextContent)
    assert PUBLIC_SOURCES_POINTER in block.text
    assert SOURCES_POINTER not in block.text
    assert block.text.splitlines()[-1] == child.content[0].text.splitlines()[-1]  # type: ignore[union-attr]


async def test_a_bare_spec_download_refuses_frame_ref_incomplete_on_mcp() -> None:
    child = await download_data(frame_ref={"spec_id": _RESOLVED["spec_id"]})

    shaped = shape_result(child, tool=await data_mcp.get_tool("download_data"))

    assert shaped.meta is not None
    assert shaped.meta[REFUSAL_META_KEY]["code"] == "frame_ref_incomplete"
    assert EXPORT_META_KEY not in shaped.meta


async def test_a_v2_search_digest_names_the_served_years_of_a_part_that_sent_no_time() -> None:
    answer = {
        "status": "definite",
        "parts": [
            {
                "status": "definite",
                "question": "aid",
                "dataset": {"id": "spec_" + "1" * 32},
                "sentence": "Aid.",
                "coverage": {"kind": "exact", "from": 2000, "to": 2023},
            }
        ],
    }
    child = answer_result(answer, descriptions={}, parts=[SearchPart(variable="aid")])

    shaped = shape_result(child, tool=await data_mcp.get_tool("search"))

    (block,) = shaped.content
    assert isinstance(block, TextContent)
    assert "data for 2000 to 2023" in block.text


_SITE = "https://developmentfinance.org"
_RESOLVED = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "5" * 32}
_VERSION_PATH = f"/v2/datasets/{_RESOLVED['spec_id']}/versions/{_RESOLVED['content_version']}"
_EXPORT_PATH = f"{_VERSION_PATH}/data?format=csv"


@pytest.fixture
def _exports_door() -> Iterator[None]:
    """dfo-apis serving the version `_RESOLVED` on its version facts (route 10); any other
    request fails the test."""
    csv = {"href": _EXPORT_PATH, "bytes": 100, "sha256": "f" * 64, "state": "stored"}
    facts = version_facts(
        _RESOLVED["spec_id"],
        _RESOLVED["content_version"],
        coverage={"rows": 2},
        citation=[{"source": "OECD", "licence": "OECD Terms and Conditions"}],
        files={"csv": csv},
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert (request.method, request.url.path) == ("GET", _VERSION_PATH)
        return httpx2.Response(200, json=facts)

    set_store(InMemoryMaterialisationStore())
    client_holder.set_client(
        UpstreamClient(
            settings=DataMcpSettings(dfo_site_origin=_SITE),
            transport=StubTransport(handler, apis=DataMcpSettings().dfo_apis_url),
        )
    )
    yield
    client_holder.set_client(None)
    set_store(None)


async def test_a_reading_names_its_frame_beside_the_link_to_its_stored_version() -> None:
    """The frame is a rendering only this server holds, so its id opens nothing at dfo-apis."""
    facts = version_facts(_RESOLVED["spec_id"], "cv_" + "9" * 32)
    child = version_result(
        facts,
        RegisteredFrame(
            ref=FrameRef(**_RESOLVED),
            columns=(),
            role_keys=(),
            stat_var_count=1,
            units=(),
            alone={},
        ),
    )

    shaped = shape_result(child, tool=await data_mcp.get_tool("get_data"))

    (block,) = shaped.content
    assert isinstance(block, TextContent)
    assert facts["cite_as"] in block.text
    assert block.text.endswith(frame_line(**_RESOLVED))


@pytest.mark.usefixtures("_exports_door")
async def test_a_download_names_its_version_and_keeps_its_link_on_mcp() -> None:
    """A download of a full pair, as `/mcp` answers it, names the version in its text,
    with the link once, and keeps the link and the pair in `_meta`."""
    child = await download_data(frame_ref=dict(_RESOLVED))

    shaped = shape_result(child, tool=await data_mcp.get_tool("download_data"))

    assert shaped.structured_content is None
    (block,) = shaped.content
    assert isinstance(block, TextContent)
    url = f"{_SITE}{_EXPORT_PATH}"
    assert block.text.count(frame_line(**_RESOLVED)) == 1
    assert block.text.count(url) == 1
    assert shaped.meta == {
        EXPORT_META_KEY: {
            "link": {
                "type": "resource_link",
                "uri": url,
                "name": f"{_RESOLVED['content_version']}.csv",
                "mimeType": "text/csv",
                "size": 100,
            },
            "frame_ref": _RESOLVED,
            "exported_frame_ref": _RESOLVED,
        }
    }
