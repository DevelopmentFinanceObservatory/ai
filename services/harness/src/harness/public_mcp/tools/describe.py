"""`describe`: explain any reference a DFO result names, dispatched by its prefix.

`ref` is one reference, a frame's `{spec_id, content_version}` pair, or a list of up
to `catalogue.MAX_DESCRIBE_IDS` graph ids, as `catalogue.DESCRIBE_SCHEMA` declares it.
`describe_ref` decides each reference's form before any child call, and sends it to the
tool that explains it:

- `op:<name>`: the operation's signature and full input schema from the catalogue
  (`harness.public_mcp.catalogue.Catalogue`), answered here.
- `skill:<id>`, or `skill:<id>/<path>` for one file of it: data-mcp's `get_skill`.
- `sources`: data-mcp's `sources`, the catalogue of what DFO holds; `provenance/...`:
  `sources` on that dataset's ref.
- A `{spec_id, content_version}` pair a result returned (`catalogue.frame_pair`):
  presentation-mcp's `describe_frame` on that version of the frame. A bare `spec_` id
  (`catalogue.SPEC_ID`): `describe_frame` on the id alone, which reads the frame's
  newest version. `dimension` and `query` pass on either way. A bare `ops_` id names no
  frame alone, so it is refused, `frame_ref_incomplete`; any other pair, or `spec_` id,
  `request_invalid`.
- `cmp_...` matching presentation-mcp's component id pattern: its `describe_component`,
  with `revision` passed on, whose reply names the component and summarises its
  values. presentation-mcp carries the view shell in `_meta` under
  `common.mcp.meta_keys.VIEW_SHELL_META_KEY`, where a view that re-reads its
  component through `describe` finds it. Any other `cmp_` reference is refused,
  `request_invalid`.
- A list: data-mcp's `describe` on those graph ids.
- Any other string: data-mcp's `describe` on that graph id. When it answers with one
  node of kind `dataset` or `provenance`, whose card holds no documentation, `sources`
  on the same ref answers in its place. A `sources` refusal is logged and leaves the
  `describe` answer.

`dimension` and `query` apply to a frame and `revision` to a component; any of them
beside another form of reference refuses `request_invalid`, naming it in `fix.argument`
(`_stray_argument`). The call built for the child is checked against that child tool's
listed schema (`Catalogue.child_schema`) before it is sent, and a problem refuses
`request_invalid`, each problem's field named by the public argument it came from
(`_PUBLIC_ARGUMENT`). Every child call runs through an
`harness.public_mcp.ops.executor.OpExecutor`. A child's success comes back as it gave it, and its
refusal as `describe`'s own (`harness.public_mcp.ops.answers.public_refusal`).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, override

from common.apis.components import COMPONENT_ID
from common.mcp.echoed_text import truncate_value
from common.mcp.refusal import RetryMode
from fastmcp.tools.base import Tool, ToolResult
from mcp.types import TextContent, ToolAnnotations
from presentation_mcp.assembler.refusals import COMPONENT_ID_PATTERN
from presentation_mcp.settings import settings as presentation_settings
from pydantic import PrivateAttr

from harness.public_mcp.catalogue import (
    DESCRIBE,
    DESCRIBE_DESCRIPTION,
    DESCRIBE_SCHEMA,
    SPEC_ID,
    Catalogue,
    compact_json,
    frame_pair,
)
from harness.public_mcp.ops.answers import as_tool_result, public_refusal, refused_op
from harness.public_mcp.ops.executor import OpExecutor, OpResult
from harness.public_mcp.tools.steps.run import argument_problems

logger = logging.getLogger(__name__)

OP_PREFIX = "op:"
SKILL_PREFIX = "skill:"
FRAME_PREFIXES = ("spec_", "ops_")
COMPONENT_PREFIX = "cmp_"
SOURCES = "sources"
PROVENANCE_PREFIX = "provenance/"
DERIVED_PREFIX = "ops_"
SPEC_PREFIX = "spec_"
# The graph node kinds whose documentation `sources` reads.
_DOCUMENTED_KINDS = frozenset({"dataset", "provenance"})
_SEGMENT = re.compile(r"[.\[]")
# The public argument each argument of a child call `describe` builds comes from.
_PUBLIC_ARGUMENT = {
    "ids": "ref",
    "frame_ref": "ref",
    "skill_id": "ref",
    "path": "ref",
    "component_id": "ref",
    "ref": "ref",
    "dimension": "dimension",
    "query": "query",
    "revision": "revision",
}

type CatalogueSource = Callable[[], Awaitable[Catalogue]]


async def describe_ref(
    arguments: Mapping[str, Any], *, catalogue: Catalogue, executor: OpExecutor
) -> OpResult:
    """The answer to `describe` with `arguments`, which `DESCRIBE_SCHEMA` admits."""
    ref = arguments["ref"]
    if (stray := _stray_argument(ref, arguments)) is not None:
        return _refused_stray(stray)
    if isinstance(ref, str) and ref.startswith(OP_PREFIX):
        return describe_op(ref.removeprefix(OP_PREFIX), catalogue=catalogue)
    if (refused := _refused_form(ref)) is not None:
        return refused
    tool, call = _route(ref, arguments)
    schema = catalogue.child_schema(tool)
    if schema is not None and (problems := argument_problems(schema, call)):
        return _refused_call(problems)
    answer = await executor.call(tool, call)
    if tool == "describe" and isinstance(ref, str) and _is_documented_node(answer):
        answer = await _documentation_or(answer, ref, catalogue=catalogue, executor=executor)
    return public_refusal(answer, name=DESCRIBE)


def _is_documented_node(answer: OpResult) -> bool:
    """Whether `answer`, the graph `describe` of one id, succeeded with exactly one node
    of a kind `sources` documents."""
    if not answer.ok:
        return False
    nodes = (answer.structured_content or {}).get("nodes")
    return (
        isinstance(nodes, list)
        and len(nodes) == 1
        and isinstance(nodes[0], Mapping)
        and nodes[0].get("kind") in _DOCUMENTED_KINDS
    )


async def _documentation_or(
    answer: OpResult, ref: str, *, catalogue: Catalogue, executor: OpExecutor
) -> OpResult:
    """`sources` on `ref`, or `answer` when that call is refused."""
    call = {"ref": ref}
    schema = catalogue.child_schema("sources")
    if schema is not None and argument_problems(schema, call):
        return answer
    documentation = await executor.call("sources", call)
    if documentation.ok:
        return documentation
    logger.warning(
        "describe: sources refused ref=%s code=%s", truncate_value(ref), documentation.code
    )
    return answer


def _native_component(ref: str) -> bool:
    return bool(presentation_settings().v2_components_enabled and COMPONENT_ID.fullmatch(ref))


def _refused_form(ref: str | list[str] | Mapping[str, Any]) -> OpResult | None:
    """The refusal of a reference no child tool can explain as written, `None` for one
    `_route` sends."""
    if isinstance(ref, Mapping) and frame_pair(ref) is None:
        return _refused_ref(
            "is no {spec_id, content_version} pair a get_data or analysis result returned"
        )
    if not isinstance(ref, str):
        return None
    if ref.startswith(COMPONENT_PREFIX) and not COMPONENT_ID_PATTERN.fullmatch(ref):
        return _refused_ref(
            f"{truncate_value(ref)!r} is no component id: one is the cmp_ id a chart returned"
        )
    if ref.startswith(DERIVED_PREFIX):
        return refused_op(
            DESCRIBE,
            code="frame_ref_incomplete",
            retry_mode=RetryMode.CORRECT_AND_RETRY,
            message=(
                f"{truncate_value(ref)} names no frame alone: pass ref as the "
                "{spec_id, content_version} pair the result that made it returned."
            ),
            fix={"argument": "ref"},
        )
    if ref.startswith(SPEC_PREFIX) and not SPEC_ID.fullmatch(ref):
        return _refused_ref(
            f"{truncate_value(ref)!r} is no spec_id: one is the spec_ id a search returned"
        )
    return None


# The arguments beside `ref` each form of reference takes; any other form takes none.
_FRAME_ARGUMENTS = ("dimension", "query")
_COMPONENT_ARGUMENTS = ("revision",)
_REF_ARGUMENTS = (*_FRAME_ARGUMENTS, *_COMPONENT_ARGUMENTS)


def _stray_argument(ref: object, arguments: Mapping[str, Any]) -> str | None:
    """The first argument beside `ref` that `ref`'s form does not take, if any."""
    if isinstance(ref, Mapping) or (isinstance(ref, str) and ref.startswith(FRAME_PREFIXES)):
        takes = _FRAME_ARGUMENTS
    elif isinstance(ref, str) and (ref.startswith(COMPONENT_PREFIX) or _native_component(ref)):
        takes = _COMPONENT_ARGUMENTS
    else:
        takes = ()
    return next((name for name in _REF_ARGUMENTS if name in arguments and name not in takes), None)


def _refused_stray(argument: str) -> OpResult:
    """`describe`'s refusal of `argument`, which the form of the call's `ref` does not
    take."""
    takes = {"dimension": "a frame", "query": "a frame", "revision": "a cmp_ component"}
    return refused_op(
        DESCRIBE,
        code="request_invalid",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message=(
            f"{argument} applies only when ref is {takes[argument]}. "
            f"Call describe again without {argument}."
        ),
        fix={"argument": argument},
    )


def _refused_ref(problem: str) -> OpResult:
    return refused_op(
        DESCRIBE,
        code="request_invalid",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message=f"ref {problem}.",
        fix={"argument": "ref"},
    )


def _refused_call(problems: list[dict[str, str]]) -> OpResult:
    """`describe`'s refusal of a child call it built that the child's schema refuses,
    each problem's field named by the public argument it came from."""
    public = [{**problem, "field": _public_path(problem["field"])} for problem in problems]
    lines = "; ".join(f"{p['field']}: {p['say']}" for p in public)
    return refused_op(
        DESCRIBE,
        code="request_invalid",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message=f"The arguments to describe do not name a reference it explains: {lines}",
        fix={"argument": _SEGMENT.split(public[0]["field"], maxsplit=1)[0], "problems": public},
    )


def _public_path(path: str) -> str:
    """`path`, a problem's path in a child call `describe` built, with its first segment
    the public argument it came from."""
    path = path.lstrip(".")
    first = _SEGMENT.split(path, maxsplit=1)[0]
    return _PUBLIC_ARGUMENT.get(first, "ref") + path[len(first) :]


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
    if ref.startswith(COMPONENT_PREFIX) or _native_component(ref):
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
            message=(
                f"No operation is named {truncate_value(op)!r}. "
                f"Operations: {', '.join(catalogue.ops)}."
            ),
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
                read_only_hint=True,
                destructive_hint=False,
                open_world_hint=False,
            ),
        )
        tool._catalogue = catalogue
        tool._executor = executor
        return tool

    @override
    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        if problems := argument_problems(DESCRIBE_SCHEMA, arguments):
            lines = "; ".join(f"{p['field']}: {p['say']}" for p in problems)
            result = refused_op(
                DESCRIBE,
                code="request_invalid",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message=f"The arguments to describe do not match its input schema: {lines}",
                fix={"problems": problems},
            )
        else:
            result = await describe_ref(
                arguments, catalogue=await self._catalogue(), executor=self._executor
            )
        return as_tool_result(result, tool=DESCRIBE, accepted=list(DESCRIBE_SCHEMA["properties"]))
