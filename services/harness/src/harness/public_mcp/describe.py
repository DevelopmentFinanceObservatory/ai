"""`describe`: explain any reference a DFO result names, dispatched by its prefix.

`ref` is one reference, a frame's `{spec_id, content_version}` pair, or a list of up
to `catalogue.MAX_DESCRIBE_IDS` graph ids, as `catalogue.DESCRIBE_SCHEMA` declares it.
`describe_ref` sends a reference to the tool that explains it:

- `op:<name>`: the operation's signature and full input schema from the catalogue
  (`harness.public_mcp.catalogue.Catalogue`), answered here.
- `skill:<id>`, or `skill:<id>/<path>` for one file of it: data-mcp's `get_skill`.
- `sources`: data-mcp's `sources`, the catalogue of what DFO holds; `provenance/...`:
  `sources` on that dataset's ref.
- A `{spec_id, content_version}` pair: presentation-mcp's `describe_frame` on that
  version of the frame, the rendering the result that named it returned. A bare
  `spec_...` id: `describe_frame` on the id alone, which reads the frame's newest
  version. `dimension` and `query` pass on either way. A bare `ops_...` id names no
  frame alone, so it is refused here, `frame_ref_incomplete`, before any child call.
- `cmp_...`: presentation-mcp's `describe_component`, with `revision` passed on, and
  `include_projection` `full`, so the reply carries the component's Markdown table
  (`describe` declares no MCP App view, so a host draws none).
- A list, and any other string: data-mcp's `describe` on those graph ids.

Every child call runs through an `harness.public_mcp.ops.OpExecutor`. A child's success
comes back as it gave it, and its refusal as `describe`'s own
(`harness.public_mcp.ops.public_refusal`), naming `describe` and its arguments: each of
the child's arguments the reference stands for is `ref` (`RENAMED`). A `cmp_` reference
that is no component id is refused here, before any child call.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any, override

from common.refusal import RetryMode
from fastmcp.tools.base import Tool, ToolResult
from mcp.types import TextContent, ToolAnnotations
from pydantic import PrivateAttr

from harness.public_mcp.catalogue import (
    DESCRIBE,
    DESCRIBE_DESCRIPTION,
    DESCRIBE_SCHEMA,
    Catalogue,
    compact_json,
)
from harness.public_mcp.chart import COMPONENT_ID, as_tool_result
from harness.public_mcp.ops import OpExecutor, OpResult, public_refusal, refused_op
from harness.public_mcp.refusals import PublicCaller
from harness.public_mcp.steps import schema_problems

OP_PREFIX = "op:"
SKILL_PREFIX = "skill:"
FRAME_PREFIXES = ("spec_", "ops_")
COMPONENT_PREFIX = "cmp_"
SOURCES = "sources"
PROVENANCE_PREFIX = "provenance/"
DERIVED_PREFIX = "ops_"
# The arguments of the child tools `describe` sends a reference to that `ref` stands for.
RENAMED = {
    "ids": "ref",
    "frame_ref": "ref",
    "skill_id": "ref",
    "path": "ref",
    "component_id": "ref",
}
CALLER = PublicCaller(
    name=DESCRIBE,
    kind="tool",
    accepted=tuple(DESCRIBE_SCHEMA["properties"]),
    renamed=RENAMED,
)

type CatalogueSource = Callable[[], Awaitable[Catalogue]]


async def describe_ref(
    arguments: Mapping[str, Any], *, catalogue: Catalogue, executor: OpExecutor
) -> OpResult:
    """The answer to `describe` with `arguments`, which `DESCRIBE_SCHEMA` admits."""
    ref = arguments["ref"]
    if isinstance(ref, str) and ref.startswith(OP_PREFIX):
        return describe_op(ref.removeprefix(OP_PREFIX), catalogue=catalogue)
    if (
        isinstance(ref, str)
        and ref.startswith(COMPONENT_PREFIX)
        and not COMPONENT_ID.fullmatch(ref)
    ):
        return refused_op(
            DESCRIBE,
            code="request_invalid",
            retry_mode=RetryMode.CORRECT_AND_RETRY,
            message=f"{ref!r} is no component id: one is the cmp_ id a chart's reply returned.",
            fix={"tool": DESCRIBE, "argument": "ref"},
        )
    if isinstance(ref, str) and ref.startswith(DERIVED_PREFIX):
        return refused_op(
            DESCRIBE,
            code="frame_ref_incomplete",
            retry_mode=RetryMode.CORRECT_AND_RETRY,
            message=(
                f"{ref} names no frame alone: pass ref as the {{spec_id, content_version}} "
                "pair the result that made it returned."
            ),
            fix={"tool": DESCRIBE, "argument": "ref"},
        )
    tool, call = _route(ref, arguments)
    return public_refusal(await executor.call(tool, call), caller=CALLER)


def _route(
    ref: str | list[str] | Mapping[str, str], arguments: Mapping[str, Any]
) -> tuple[str, dict[str, Any]]:
    """The child tool that explains `ref`, and the arguments it takes."""
    if isinstance(ref, list):
        return "describe", {"ids": ref}
    if isinstance(ref, Mapping) or ref.startswith(FRAME_PREFIXES):
        frame = dict(ref) if isinstance(ref, Mapping) else {"spec_id": ref}
        return "describe_frame", {"frame_ref": frame} | _given(
            dimension=arguments.get("dimension"), query=arguments.get("query")
        )
    if ref.startswith(SKILL_PREFIX):
        skill_id, _, path = ref.removeprefix(SKILL_PREFIX).partition("/")
        return "get_skill", {"skill_id": skill_id} | _given(path=path or None)
    if ref == SOURCES or ref.startswith(PROVENANCE_PREFIX):
        return "sources", _given(ref=None if ref == SOURCES else ref)
    if ref.startswith(COMPONENT_PREFIX):
        return "describe_component", {
            "component_id": ref,
            "include_projection": "full",
        } | _given(revision=arguments.get("revision"))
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
