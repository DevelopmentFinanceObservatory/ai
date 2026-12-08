"""Every `ToolSurface.call_tool` names its op by its catalogue name, `op: str`.

The guard reads the harness's `src`, the repo's `evals` and the scripted
harness doubles in `testkit.harness`. Two other call
shapes share the method name and are told apart by their arguments: the
analysis `CallTool` (`harness.cards.rolling.recipe_replay`), which passes `name=`, and an
MCP client or FastMCP server, which takes the tool name positionally. Each is
allowed only in the files listed for it.
"""

import ast
from collections.abc import Iterator
from pathlib import Path

import testkit.harness

import evals

_HARNESS = Path(__file__).resolve().parents[3]
_SRC = _HARNESS / "src"
_EVALS = Path(evals.__file__).parent
_TESTKIT = Path(testkit.harness.__file__).parents[2]

_SURFACE_PARAMETERS = ("op", "arguments", "on_progress")
# The analysis `CallTool`, keyword `name`: its implementations and its callers.
_NAMED_DEFINITIONS = {"harness/studio/refresh.py"}
_NAMED_CALLS = {"harness/cards/rolling/recipe_replay.py"}
# MCP clients and FastMCP servers, which take the tool name positionally.
_POSITIONAL_CALLS = {
    "harness/pipeline/surface/vouched.py",
    "harness/public_mcp/ops/executor.py",
    "model_view/capture.py",
    "planner_entry/record.py",
    "testkit/harness/data_mcp_definitions.py",
}
# Floors on what the guard reads; fewer means a surface or a caller left its
# sight, such as one renamed from `call_tool`.
_MIN_DEFINITIONS = 15
_MIN_CALLS = 21

# The files under `src` that may name `ToolId`: the workflow terms that define it
# and the plan, compilation and execution code that reads a step's tool.
# `harness.pipeline.execution.run` keeps `ToolId` for the step it runs
# (`_record_attempt`). Every other file under `src/harness` and the planner-entry
# and Studio evals calls or implements the surface by op and names no `ToolId`.
_MAY_NAME_TOOL_ID = frozenset(
    {
        "harness/db/legacy_steps.py",
        "harness/pipeline/compilation/checks/width.py",
        "harness/pipeline/compilation/issues.py",
        "harness/pipeline/compilation/state.py",
        "harness/pipeline/early_mint.py",
        "harness/pipeline/execution/outcomes.py",
        "harness/pipeline/execution/run.py",
        "harness/pipeline/surface/capabilities.py",
        "harness/pipeline/surface/frame_columns.py",
        "harness/plan/terms/workflow.py",
    }
)


def _no_tool_id() -> Iterator[Path]:
    """Every file under `src/harness`, `evals/src/evals/planner_entry`, `evals/src/evals/studio` and
    `testkit.harness` outside `_MAY_NAME_TOOL_ID`."""
    for path in sorted((_SRC / "harness").rglob("*.py")):
        if path.relative_to(_SRC).as_posix() not in _MAY_NAME_TOOL_ID:
            yield path
    for root in (_EVALS / "planner_entry", _EVALS / "studio", _TESTKIT / "testkit" / "harness"):
        yield from sorted(root.rglob("*.py"))


def _faults(source: str, path: str) -> tuple[list[str], int, int]:
    """The `call_tool` definitions and calls in `source` that break the surface's
    shape, as `line: reason`, and how many surface definitions and calls it holds."""
    faults: list[str] = []
    definitions = calls = 0
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == "call_tool":
            parameters = node.args
            keywords = tuple(argument.arg for argument in parameters.kwonlyargs)
            if keywords == ("name", "arguments") and path in _NAMED_DEFINITIONS:
                continue
            definitions += 1
            op = parameters.kwonlyargs[0] if parameters.kwonlyargs else None
            if (
                [argument.arg for argument in parameters.posonlyargs + parameters.args] != ["self"]
                or parameters.vararg is not None
                or parameters.kwarg is not None
                or keywords != _SURFACE_PARAMETERS
                or op is None
                or op.annotation is None
                or ast.unparse(op.annotation) != "str"
            ):
                faults.append(f"{node.lineno}: def call_tool({ast.unparse(parameters)})")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "call_tool"
        ):
            passed = {keyword.arg for keyword in node.keywords}
            if node.args and path in _POSITIONAL_CALLS:
                continue
            if "name" in passed and path in _NAMED_CALLS:
                continue
            calls += 1
            if (
                node.args
                or None in passed
                or not {"op", "arguments"} <= passed <= set(_SURFACE_PARAMETERS)
            ):
                faults.append(f"{node.lineno}: {ast.unparse(node)}")
    return faults, definitions, calls


def _sources() -> Iterator[tuple[Path, str]]:
    for root, base in (
        (_SRC, _SRC),
        (_EVALS, _EVALS),
        (_TESTKIT / "testkit" / "harness", _TESTKIT),
    ):
        for path in sorted(root.rglob("*.py")):
            yield path, path.relative_to(base).as_posix()


def _names_tool_id(source: str) -> list[int]:
    """Lines of `source` that import or name `ToolId`."""
    return sorted(
        {
            node.lineno
            for node in ast.walk(ast.parse(source))
            if (isinstance(node, ast.Name) and node.id == "ToolId")
            or (isinstance(node, ast.Attribute) and node.attr == "ToolId")
            or (
                isinstance(node, ast.ImportFrom)
                and any(alias.name == "ToolId" for alias in node.names)
            )
        }
    )


def test_the_guard_reads_a_surface_named_by_tool_as_a_fault() -> None:
    source = (
        "class S:\n"
        "    async def call_tool(self, *, tool: ToolId, arguments, on_progress=None): ...\n"
        "    async def call_tool(self, *, op: str, arguments, **kwargs): ...\n"
        "    async def call_tool(self, *, op: str, arguments, on_progress=None): ...\n"
        "s.call_tool(tool=t, arguments={})\n"
        "s.call_tool(op='get_data', arguments={}, **extra)\n"
        "s.call_tool('get_data', {})\n"
        "s.call_tool(name='aggregate', arguments={})\n"
        "s.call_tool(op='get_data', arguments={})\n"
    )

    faults, definitions, calls = _faults(source, "x.py")

    assert [int(fault.split(":")[0]) for fault in faults] == [2, 3, 5, 6, 7, 8]
    assert (definitions, calls) == (3, 5)
    assert _names_tool_id("from planner.workflow import ToolId\nToolId(server='a', name='b')") == [
        1,
        2,
    ]


def test_every_surface_call_tool_takes_and_passes_an_op_name() -> None:
    faults: list[str] = []
    definitions = calls = 0
    for path, relative in _sources():
        found, defined, called = _faults(path.read_text(), relative)
        faults += [f"{relative}:{fault}" for fault in found]
        definitions += defined
        calls += called

    assert faults == []
    assert definitions >= _MIN_DEFINITIONS
    assert calls >= _MIN_CALLS


def test_the_surface_s_callers_and_implementations_name_no_tool_id() -> None:
    named = {
        path.relative_to(_HARNESS.parents[1]).as_posix(): lines
        for path in _no_tool_id()
        if (lines := _names_tool_id(path.read_text()))
    }

    assert named == {}
    assert sorted(name for name in _MAY_NAME_TOOL_ID if not (_SRC / name).is_file()) == []
