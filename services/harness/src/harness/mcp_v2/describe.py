"""`describe`: explain any reference a DFO result names, dispatched by its prefix.

`ref` is one reference, or a list of up to `MAX_IDS` graph ids. `describe_ref` sends a
reference to the tool that explains it:

- `op:<name>`: the operation's signature and full input schema from the S2 catalogue
  (`harness.mcp_v2.catalogue.Catalogue`), answered here.
- `skill:<id>`, or `skill:<id>/<path>` for one file of it: data-mcp's `get_skill`.
- `sources`: data-mcp's `sources`, the catalogue of what DFO holds; `provenance/...`:
  `sources` on that dataset's ref.
- `spec_...` and `ops_...`: presentation-mcp's `describe_frame` on that frame, newest
  version, with `dimension` and `query` passed on.
- `cmp_...`: presentation-mcp's `describe_component`, with `revision` passed on.
- A list, and any other string: data-mcp's `describe` on those graph ids.

Every child call runs through an `harness.mcp_v2.ops.OpExecutor`, and the child's
answer, refusals included, comes back as it gave it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any, override

from common.refusal import RetryMode
from fastmcp.tools.base import Tool, ToolResult
from mcp.types import TextContent, ToolAnnotations
from pydantic import PrivateAttr

from harness.mcp_v2.catalogue import Catalogue, compact_json
from harness.mcp_v2.chart import as_tool_result
from harness.mcp_v2.ops import OpExecutor, OpResult, refused_op
from harness.mcp_v2.steps import schema_problems

DESCRIBE = "describe"
MAX_IDS = 8
OP_PREFIX = "op:"
SKILL_PREFIX = "skill:"
FRAME_PREFIXES = ("spec_", "ops_")
COMPONENT_PREFIX = "cmp_"
SOURCES = "sources"
PROVENANCE_PREFIX = "provenance/"

DESCRIBE_DESCRIPTION = (
    "Explain any DFO reference: a graph id (country/KEN), a frame or ops_ result "
    "(dimensions, values, periods), a component id, a dataset ref, 'sources' for what DFO "
    "holds, 'skill:<id>' for a skill, or 'op:<name>' for an operation's full input schema."
)
DESCRIBE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ref"],
    "properties": {
        "ref": {
            "description": f"One reference, or up to {MAX_IDS} graph ids.",
            "anyOf": [
                {"type": "string", "minLength": 1},
                {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": MAX_IDS,
                },
            ],
        },
        "dimension": {
            "type": "string",
            "description": "For a frame: list this dimension's values.",
        },
        "query": {"type": "string", "description": "For a frame: filter dimension values by text."},
        "revision": {
            "type": "integer",
            "minimum": 1,
            "description": "For a component: an earlier revision.",
        },
    },
}

type CatalogueSource = Callable[[], Awaitable[Catalogue]]


async def describe_ref(
    arguments: Mapping[str, Any], *, catalogue: Catalogue, executor: OpExecutor
) -> OpResult:
    """The answer to `describe` with `arguments`, which `DESCRIBE_SCHEMA` admits."""
    ref = arguments["ref"]
    if isinstance(ref, str) and ref.startswith(OP_PREFIX):
        return describe_op(ref.removeprefix(OP_PREFIX), catalogue=catalogue)
    tool, call = _route(ref, arguments)
    return await executor.call(tool, call)


def _route(ref: str | list[str], arguments: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """The child tool that explains `ref`, and the arguments it takes."""
    if isinstance(ref, list):
        return "describe", {"ids": ref}
    if ref.startswith(SKILL_PREFIX):
        skill_id, _, path = ref.removeprefix(SKILL_PREFIX).partition("/")
        return "get_skill", {"skill_id": skill_id} | _given(path=path or None)
    if ref == SOURCES or ref.startswith(PROVENANCE_PREFIX):
        return "sources", _given(ref=None if ref == SOURCES else ref)
    if ref.startswith(FRAME_PREFIXES):
        extra = _given(dimension=arguments.get("dimension"), query=arguments.get("query"))
        return "describe_frame", {"frame_ref": {"spec_id": ref}} | extra
    if ref.startswith(COMPONENT_PREFIX):
        return "describe_component", {"component_id": ref} | _given(
            revision=arguments.get("revision")
        )
    return "describe", {"ids": [ref]}


def describe_op(op: str, *, catalogue: Catalogue) -> OpResult:
    """`op`'s signature and full input schema, or `op_unknown` naming every op."""
    if op not in catalogue.schemas:
        return refused_op(
            DESCRIBE,
            code="op_unknown",
            retry_mode=RetryMode.CORRECT_AND_RETRY,
            message=f"No operation is named {op!r}. Operations: {', '.join(catalogue.ops)}.",
            fix={"ops": list(catalogue.ops)},
        )
    text = (
        f"{catalogue.signature(op)}\n\nFull input schema for {op}:\n"
        f"{compact_json(catalogue.op_schema(op))}"
    )
    return OpResult(op=DESCRIBE, content=[TextContent(type="text", text=text)])


def _given(**arguments: Any) -> dict[str, Any]:
    return {name: value for name, value in arguments.items() if value is not None}


class DescribeTool(Tool):
    """The `describe` tool: `describe_ref` on the arguments a caller sends, checked
    first against `DESCRIBE_SCHEMA`."""

    _catalogue: CatalogueSource = PrivateAttr()
    _executor: OpExecutor = PrivateAttr()

    @classmethod
    def build(cls, *, catalogue: CatalogueSource, executor: OpExecutor) -> DescribeTool:
        tool = cls(
            name=DESCRIBE,
            title="Describe a reference",
            description=DESCRIBE_DESCRIPTION,
            parameters=DESCRIBE_SCHEMA,
            annotations=ToolAnnotations(
                title="Describe a reference",
                readOnlyHint=True,
                destructiveHint=False,
                openWorldHint=False,
            ),
        )
        tool._catalogue = catalogue
        tool._executor = executor
        return tool

    @override
    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        if problems := schema_problems(DESCRIBE_SCHEMA, arguments, prefix=DESCRIBE):
            lines = "; ".join(f"{p['path']}: {p['problem']}" for p in problems)
            result = refused_op(
                DESCRIBE,
                code="request_invalid",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message=f"The arguments to describe do not match its input schema: {lines}",
                fix={"problems": problems, "accepted": list(DESCRIBE_SCHEMA["properties"])},
            )
        else:
            result = await describe_ref(
                arguments, catalogue=await self._catalogue(), executor=self._executor
            )
        return as_tool_result(result)
