"""How `run_steps` reads the frame a step names, and how a chart reads its frame once."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import pytest
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_verdict import RecordVerdict, Verdict
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from fastmcp.tools.base import ToolResult
from harness.public_mcp.catalogue import read_catalogue
from harness.public_mcp.combined import CHILDREN
from harness.public_mcp.ops.executor import OpResult, op_result
from harness.public_mcp.server.middleware import public_tool
from harness.public_mcp.tools.chart.readers import ReadOnce
from harness.public_mcp.tools.steps.macros import stated_facts
from harness.public_mcp.tools.steps.validate import validate_plan

pytestmark = pytest.mark.usefixtures("native_readers")

_FRAME = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "2" * 32}


async def test_a_frame_named_beside_a_steps_arguments_is_read_as_one_of_them() -> None:
    catalogue = await read_catalogue(CHILDREN, shape=public_tool)
    where = [{"column": "year", "op": "ge", "value": 2020}]
    step = {"id": "f", "op": "filter", "frame_ref": _FRAME, "args": {"where": where}}

    plan, _ = validate_plan({"steps": [step]}, catalogue=catalogue, ops={"filter"})

    assert plan.steps[0]["args"] == {"frame_ref": _FRAME, "where": where}


class _UnreadStore(InMemoryMaterialisationStore):
    """A store whose backend fails every read of a mint record."""

    async def get_mint_record(self, ref: FrameRef) -> Any:
        raise OSError("the store is down")


@pytest.fixture
def unread_store() -> Iterator[None]:
    set_store(_UnreadStore())
    yield
    set_store(None)


@pytest.mark.usefixtures("unread_store")
async def test_a_frame_whose_record_went_unread_states_the_failed_read() -> None:
    """The macros refuse with it to be called again, and do not say the frame is not held."""
    assert await stated_facts(_FRAME) == RecordVerdict(verdict=Verdict.RETRY, service="frame-store")


async def test_a_refused_describe_frame_is_asked_again_and_an_answer_is_kept() -> None:
    answers = [
        ToolResult(content=[], structured_content={"code": "service_unavailable"}, is_error=True),
        ToolResult(content=[], structured_content={"coverage": ["2022"]}),
    ]

    class _Inner:
        async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
            return op_result(tool, answers.pop(0))

    reader = ReadOnce(_Inner())
    read = [await reader.call("describe_frame", {"frame_ref": _FRAME}) for _ in range(3)]

    assert [one.ok for one in read] == [False, True, True]
    assert read[1] is read[2]
