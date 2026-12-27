"""Edits at the points where the service chooses between two readers."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from textwrap import dedent, indent

_COMMON = "packages/common/src/common"
_DATA = "services/data-mcp/src/data_mcp"
_ANALYSIS = "services/analysis-mcp/src/analysis_mcp"
_HARNESS = "services/harness/src/harness"
_PRESENTATION = "services/presentation-mcp/src/presentation_mcp"

# These definitions have no native callers. Leave the other members of their
# enclosing classes in place, including the shared stores' read limits.
_ANCHORS = {"put_anchor_record", "get_anchor_record"}
_REMOVE = {
    f"{_COMMON}/materialisation/store.py": _ANCHORS,
    f"{_COMMON}/materialisation/stores/memory.py": _ANCHORS
    | {"MAX_ANCHOR_RECORDS", "self._anchor_records"},
    f"{_COMMON}/materialisation/stores/gcs.py": _ANCHORS
    | {
        "_put_anchor_record",
        "_anchor_record_of",
        "_anchor_record_object_name",
        "_ANCHOR_RECORD_PREFIX",
    },
    f"{_ANALYSIS}/runner/verbs.py": {"resolve_anchor"},
    f"{_HARNESS}/cards/frames/readers.py": {"derived_file", "derived_warnings"},
    f"{_HARNESS}/cards/charts/rows.py": {"_open_derived", "_derived_files", "files_token"},
    f"{_HARNESS}/cards/rolling/cards.py": {"self._legacy"},
    f"{_HARNESS}/pipeline/stated_scope.py": {"_route_served"},
    f"{_PRESENTATION}/assembler/client.py": {"_legacy"},
    f"{_COMMON}/service/settings.py": {"_ReaderSettings"},
}

# Only specialise the reader selectors in the modules which dispatch to v1.
_SELECT = {
    f"{_COMMON}/materialisation/stores/holder.py",
    f"{_ANALYSIS}/server.py",
    f"{_ANALYSIS}/runner/pipeline.py",
    f"{_ANALYSIS}/runner/derived.py",
    f"{_DATA}/upstream/client.py",
    f"{_DATA}/upstream/resolution.py",
    f"{_DATA}/upstream/nodes.py",
    f"{_DATA}/upstream/catalogue_counts.py",
    f"{_DATA}/skills/client.py",
    f"{_DATA}/sources/named.py",
    f"{_DATA}/sources/tool.py",
    f"{_HARNESS}/public_mcp/tools/steps/macros.py",
    f"{_HARNESS}/studio/clients/summaries.py",
    *_REMOVE,
}

_NATIVE = {
    "client.api_readers.native",
    "self.api_readers.native",
    "runner.api_readers.native",
    "self._readers.native",
    "readers().native",
    "settings().use_bundled_skills",
    "native",
    "v2_enabled",
}
_ROLLBACK = {
    "self._legacy is not None",
    "find_spec('analysis_mcp.runner.legacy') is not None",
    "not (readers().native if native is None else native)",
}


def _name(node: ast.stmt) -> str | None:
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return node.name
    if isinstance(node, ast.AnnAssign):
        return ast.unparse(node.target)
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        return ast.unparse(node.targets[0])
    return None


def _specialise(path: str, source: str) -> str:
    """Select the native arm, preserving the original lines and comments inside it."""
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source, filename=path)
    remaining = set(_REMOVE.get(path, set()))

    def cut(node: ast.stmt, end: ast.stmt, replacement: str = "") -> None:
        start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", ()))])
        stop = end.end_lineno
        assert stop is not None
        lines[start - 1 : stop] = [replacement, *([""] * (stop - start))]

    def visit(body: list[ast.stmt]) -> None:
        for node in body:
            name = _name(node)
            if name in remaining:
                remaining.remove(name)
                cut(node, node)
                continue
            if isinstance(node, ast.ImportFrom) and ".legacy." in (node.module or ""):
                cut(node, node)
                continue
            if isinstance(node, ast.If):
                condition = ast.unparse(node.test)
                if condition == "TYPE_CHECKING" and all(
                    isinstance(n, ast.ImportFrom) and "legacy." in (n.module or "")
                    for n in node.body
                ):
                    cut(node, node)
                    continue
                if condition in _ROLLBACK or (
                    condition.removeprefix("not ") in _NATIVE and condition.startswith("not ")
                ):
                    if node.orelse and condition not in _ROLLBACK:
                        raise ValueError(f"{path}:{node.lineno}: check the rollback alternative")
                    cut(node, node)
                    continue
                if condition in _NATIVE:
                    # An unconditional return in the selected branch makes the
                    # trailing rollback call in this same block unreachable.
                    closed = isinstance(node.body[-1], ast.Return | ast.Raise) or (
                        path.endswith(("summaries.py", "readers.py", "assembler/client.py"))
                        and isinstance(node.body[-1], ast.Try)
                    )
                    first = node.body[0]
                    block = "".join(lines[first.lineno - 1 : node.body[-1].end_lineno])
                    cut(
                        node,
                        body[-1] if closed else node,
                        indent(dedent(block), " " * node.col_offset),
                    )
                    if closed:
                        break
                    continue
            for field in ("body", "orelse", "finalbody"):
                if children := getattr(node, field, None):
                    visit(children)

    visit(tree.body)
    if remaining:
        raise ValueError(f"{path}: missing deletion targets {sorted(remaining)}")
    return "".join(lines)


def _between(text: str, start: str, stop: str, replacement: str) -> str:
    if text.count(start) != 1:
        raise ValueError(f"Expected one occurrence of {start!r}")
    a = text.index(start)
    b = text.index(stop, a + len(start))
    return text[:a] + replacement + text[b:]


def _compose(path: str, text: str) -> str:
    if path == f"{_ANALYSIS}/runner/derived.py":
        text = text.replace('"items" if runner.api_readers.native else "nodes"', '"items"')
    if path == f"{_COMMON}/service/settings.py":
        text = text.replace(
            "Readers(native=_ReaderSettings().v2_graph_enabled)", "Readers(native=True)"
        )
    if path == f"{_HARNESS}/cards/charts/rows.py":
        text = text.replace("        _derived_files.reset(files_token)\n", "").replace(
            "_open_derived if derived else _open_stored", "_open_stored"
        )
    if path == f"{_HARNESS}/cards/rolling/cards.py":
        text = _between(
            text,
            "        assert self._legacy is not None",
            "    async def _admission_frame",
            "        return await _exact_window(drawn)\n\n",
        )
        return (
            text.replace("_exact_window if self._legacy is None else None", "_exact_window")
            .replace(" and self._legacy is None", "")
            .replace("allow_bare_alias=self._legacy is None", "allow_bare_alias=True")
        )
    if path == f"{_HARNESS}/pipeline/stated_scope.py":
        return _between(
            text,
            "        native = readers().native",
            "        return [TextReading.of",
            "        readings = await self._client.read_stated_scopes(texts=texts)\n",
        )
    if path == f"{_ANALYSIS}/runner/pipeline.py":
        return _between(
            text,
            "        if isinstance(frames, V2Frames):",
            "def _derive_deadline",
            "        if isinstance(frames, LegacyFrames):\n            return to_tool_result(ToolRefusal.frame_not_held(spec_id=frames.first.spec_id, content_version=frames.first.content_version))\n        return await _run_on_versions(op_spec, frames, place_level=place_level, refine=refine)\n\n\n",
        )
    if path == f"{_PRESENTATION}/assembler/client.py":
        return text.replace("self._v2 if self._readers.native else self._legacy", "self._v2")
    return text


def edit_readers(root: Path, python: str) -> None:
    changes = {
        name: _compose(name, _specialise(name, (root / name).read_text()))
        for name in sorted(_SELECT)
    }
    # The legacy analysis server alone registers the tool. Its catalogue
    # row and both expected lists of advertised tools leave with it.
    capabilities = f"{_HARNESS}/pipeline/surface/capabilities.py"
    changes[capabilities] = _between(
        (root / capabilities).read_text(),
        "    # Finds the latest period of stored frames of the earlier kind,",
        "    # Computes a step with the steps under it",
        "",
    )
    pins = "services/harness/tests/pipeline/surface/test_capabilities.py"
    pinned = (root / pins).read_text()
    if pinned.count('"resolve_anchor", ') != 1:
        raise ValueError("Check the analysis schema pins")
    changes[pins] = pinned.replace('"resolve_anchor", ', "").replace(
        "`resolve_anchor` and `resolve_definition`", "and `resolve_definition`"
    )
    surface = "services/harness/tests/pipeline/surface/test_tool_surface.py"
    tools = (root / surface).read_text()
    anchor = '        "resolve_anchor",\n'
    if tools.count(anchor) != 2:
        raise ValueError("Check both lists of analysis tools before dropping resolve_anchor")
    changes[surface] = tools.replace(anchor, "")
    # Drop only the two spies in the deleted rollback suites.
    audit = "packages/testkit/tests/test_apis_clients.py"
    changes[audit] = _between(
        (root / audit).read_text(),
        '    "services/data-mcp/tests/upstream/test_legacy_nodes.py: UpstreamClient.request":',
        "    **{",
        "",
    )
    # Supply the fixture credential before pytest imports service settings.
    # Deployed services still require an explicit credential.
    conftest = (root / "conftest.py").read_text()
    marker = 'os.environ.setdefault("PRESENTATION_PUBLIC_URL"'
    if conftest.count(marker) != 1:
        raise ValueError("Missing workspace test environment")
    changes["conftest.py"] = conftest.replace(
        marker,
        'os.environ.setdefault("LIVE_REFRESH_PRINCIPAL", "deletion-check-refresh")\n' + marker,
    )
    project = root / "pyproject.toml"
    config = project.read_text()
    for edge in (
        "harness.cards.frames.legacy.derived -> analysis_mcp.runner.legacy.derived",
        "harness.** -> data_mcp.frames.parse",
    ):
        line = f'    "{edge}",\n'
        if config.count(line) != 1:
            raise ValueError(f"Expected one import exception for {edge}")
        config = config.replace(line, "")
    for name, text in changes.items():
        ast.parse(text, filename=name)
    project.write_text(config)
    for name, text in changes.items():
        (root / name).write_text(text)
    for options in (["check", "--fix", "--select", "F401,I"], ["format"]):
        subprocess.run([python, "-m", "ruff", *options, *changes], cwd=root, check=True)
