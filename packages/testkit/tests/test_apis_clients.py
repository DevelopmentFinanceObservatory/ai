"""Every reply dfo-ai's four dfo-apis clients receive is held to the pinned contract
(`testkit.apis_clients`), however a test serves it.

Three ways past that check are found in source. `unlisted_clients` finds a client of dfo-apis
the root `conftest.py` does not name. `patched_clients` finds a method of a client patched on
its class. `unchecked_stand_ins` finds a class or namespace standing in for a client that
answers bodies no transport served, unless it holds them to the contract itself
(`testkit.stub_transport.checked_body`). `_ALLOWED` names the ones that do so on purpose,
each with its reason.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx2
import pytest
from analysis_mcp.runner.derived import RunnerClient
from common.apis.client import LiveApisClient
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream.client import UpstreamClient
from presentation_mcp.assembler.client import PlatformAssembler
from presentation_mcp.settings import Settings as PresentationSettings
from testkit.stub_transport import AUDIT_ENV, REPORT_ENV, off_contract, taken_refusals

_WORKSPACE = Path(__file__).resolve().parents[3]
_CLIENTS = (LiveApisClient, UpstreamClient, PlatformAssembler, RunnerClient)
_NAMES = frozenset(client.__name__ for client in _CLIENTS)
# The trees the suites' doubles live in.
_SUITES = (
    "packages/*/tests",
    "services/*/tests",
    "evals/tests",
    "packages/testkit/src",
    "evals/src",
)
_SOURCES = ("packages/*/src", "services/*/src")
_ALLOWED = {
    "services/data-mcp/tests/upstream/test_nodes.py: UpstreamClient.request": (
        "a spy that records the route the client names and calls the real method"
    ),
    "services/harness/tests/tools/test_orchestrator_tools.py: _CatalogueClient.request": (
        "answers GET /api/search/catalogue, a version 1 route the contract does not describe"
    ),
    "services/harness/tests/public_mcp/tools/test_macros.py: _Snapshot.request": (
        "answers a version 1 snapshot route the contract does not describe"
    ),
}

_ORIGIN = "http://apis.test"
_DATASET = "spec_" + "0" * 32
_COMPONENT = "comp_" + "0" * 26


def _stale(_: httpx2.Request) -> httpx2.Response:
    """A route 4 answer without the members the contract requires."""
    return httpx2.Response(200, json={"parts": []})


async def _stale_send(*args: object, **kwargs: object) -> httpx2.Response:
    del args, kwargs
    return httpx2.Response(200, json={"parts": []})


async def _stale_body(**_: object) -> dict[str, Any]:
    return {"parts": []}


class _Wire(httpx2.AsyncBaseTransport):
    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        return _stale(request)


class _Subclassed(httpx2.MockTransport):
    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        return await super().handle_async_request(request)


def _live(transport: httpx2.AsyncBaseTransport | None = None) -> LiveApisClient:
    return LiveApisClient(base_url=_ORIGIN, transport=transport, max_attempts=1)


def _imported(_: pytest.MonkeyPatch, folder: Path) -> LiveApisClient:
    """A client over a transport another module builds."""
    (folder / "planted_wire.py").write_text(
        "import httpx2\n"
        "def wire():\n"
        "    return httpx2.MockTransport(lambda _: httpx2.Response(200, json={'parts': []}))\n"
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(folder)
        return _live(importlib.import_module("planted_wire").wire())


def _patched(target: Callable[[LiveApisClient], object], name: str, value: object) -> Any:
    def planted(patch: pytest.MonkeyPatch, _: Path) -> LiveApisClient:
        client = _live()
        patch.setattr(target(client), name, value)
        return client

    return planted


@pytest.fixture(autouse=True)
def _enforcing(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The check refuses here, whatever mode the run lists replies in, and each refusal is
    the test's own."""
    monkeypatch.delenv(REPORT_ENV, raising=False)
    monkeypatch.delenv(AUDIT_ENV, raising=False)
    yield
    taken_refusals()


@pytest.mark.parametrize(
    "planted",
    [
        lambda *_: _live(httpx2.MockTransport(_stale)),
        _imported,
        lambda *_: _live(_Wire()),
        lambda *_: _live(_Subclassed(_stale)),
        _patched(lambda client: client._client, "send", _stale_send),
        _patched(lambda client: client._client, "request", _stale_send),
        _patched(lambda _: httpx2.AsyncClient, "send", _stale_send),
        _patched(lambda _: httpx2.AsyncClient, "request", _stale_send),
        _patched(lambda _: httpx2.AsyncHTTPTransport, "handle_async_request", _stale_send),
        _patched(lambda client: client, "_attempt", _stale_send),
        _patched(lambda client: client, "describe_dataset", _stale_body),
    ],
    ids=[
        "handler-by-name",
        "transport-from-a-helper-module",
        "own-transport",
        "transport-subclass",
        "send-on-the-instance",
        "request-on-the-instance",
        "send-on-the-class",
        "request-on-the-class",
        "network-transport-patched",
        "client-attempt-replaced",
        "client-method-replaced",
    ],
)
async def test_a_stale_reply_fails_however_it_is_served(
    planted: Callable[[pytest.MonkeyPatch, Path], LiveApisClient],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client = planted(monkeypatch, tmp_path)
    with pytest.raises(AssertionError):
        await client.describe_dataset(dataset_id=_DATASET)


def _runner(transport: httpx2.AsyncBaseTransport) -> RunnerClient:
    async def no_token() -> dict[str, str]:
        return {}

    return RunnerClient(
        base_url=_ORIGIN,
        timeout_s=1.0,
        read_timeout_s=1.0,
        caller_principal=None,
        auth=no_token,
        transport=transport,
    )


async def _by_runner(wire: httpx2.AsyncBaseTransport) -> object:
    return await _runner(wire).get(f"/v2/datasets/{_DATASET}")


async def _by_upstream(wire: httpx2.AsyncBaseTransport) -> object:
    path = f"/v2/datasets/{_DATASET}"
    settings = DataMcpSettings(dfo_apis_url=_ORIGIN)
    return await UpstreamClient(settings=settings, transport=wire).request("GET", path, route=path)


async def _by_assembler(wire: httpx2.AsyncBaseTransport) -> object:
    path = f"/v2/components/{_COMPONENT}"
    settings = PresentationSettings(dfo_apis_url=_ORIGIN)
    return await PlatformAssembler(settings=settings, transport=wire).request(
        "GET", path, route=path
    )


async def _by_live(wire: httpx2.AsyncBaseTransport) -> object:
    return await _live(wire).describe_dataset(dataset_id=_DATASET)


@pytest.mark.parametrize("read", [_by_live, _by_upstream, _by_assembler, _by_runner])
async def test_each_client_refuses_a_stale_reply_and_receives_a_marked_one(
    read: Callable[[httpx2.AsyncBaseTransport], Any],
) -> None:
    def served(*, marked: bool) -> httpx2.MockTransport:
        def handler(_: httpx2.Request) -> httpx2.Response:
            reply = httpx2.Response(200, json={"id": 7})
            return off_contract(reply, reason="a malformed body") if marked else reply

        return httpx2.MockTransport(handler)

    with pytest.raises(AssertionError, match="200: "):
        await read(served(marked=False))
    try:
        await read(served(marked=True))
    except AssertionError:
        pytest.fail("a marked reply was refused")
    except Exception:
        pass


async def test_a_replaced_method_may_raise_and_be_put_back() -> None:
    async def down(**_: object) -> None:
        raise OSError("down")

    client = _live(httpx2.MockTransport(_stale))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(client, "describe_dataset", down)
        with pytest.raises(OSError, match="down"):
            await client.describe_dataset(dataset_id=_DATASET)
    with pytest.raises(AssertionError, match="required property"):
        await client.describe_dataset(dataset_id=_DATASET)


async def test_a_refusal_the_caller_swallows_is_still_told() -> None:
    taken_refusals()
    with contextlib.suppress(Exception):
        await _by_live(httpx2.MockTransport(_stale))
    (refusal,) = taken_refusals()
    assert refusal.startswith("POST /v2/search/resolve 200: ")
    assert taken_refusals() == []


def _modules(root: Path, trees: tuple[str, ...]) -> Iterator[tuple[str, ast.Module]]:
    for tree in trees:
        for path in sorted(root.glob(f"{tree}/**/*.py")):
            relative = path.relative_to(root).as_posix()
            if path != Path(__file__) and "/.venv/" not in relative:
                yield relative, ast.parse(path.read_text())


def _called(call: ast.Call) -> str:
    return getattr(call.func, "id", getattr(call.func, "attr", ""))


def unlisted_clients(root: Path) -> list[str]:
    """Each place under `root`'s source trees that builds an `httpx2.AsyncClient` with a base
    URL outside the clients `_CLIENTS` names."""
    found = []
    for relative, module in _modules(root, _SOURCES):
        listed = {
            id(node)
            for owner in ast.walk(module)
            if isinstance(owner, ast.ClassDef) and owner.name in _NAMES
            for node in ast.walk(owner)
        }
        found += [
            f"{relative}:{node.lineno}"
            for node in ast.walk(module)
            if isinstance(node, ast.Call)
            and _called(node) == "AsyncClient"
            and any(keyword.arg == "base_url" for keyword in node.keywords)
            and id(node) not in listed
            and "/testkit/" not in relative
        ]
    return found


def patched_clients(root: Path) -> list[str]:
    """Each method of a client a suite patches on its class, as `<file>: <class>.<method>`."""
    found = []
    for relative, module in _modules(root, _SUITES):
        for node in ast.walk(module):
            if isinstance(node, ast.Call) and _called(node) == "setattr" and len(node.args) >= 2:
                target = ast.unparse(node.args[0]).strip("'\"")
                named = node.args[1]
                if isinstance(named, ast.Constant) and target.rpartition(".")[2] in _NAMES:
                    target = f"{target}.{named.value}"
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute):
                target = ast.unparse(node.targets[0])
            else:
                continue
            *_, owner, method = ("", *target.split("."))
            if owner in _NAMES and method != "aclose":
                found.append(f"{relative}: {owner}.{method}")
    return found


_BODIES = frozenset(
    name
    for name in vars(LiveApisClient)
    if not name.startswith("_") and name not in {"aclose", "is_closed"}
)


def _stands_in(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether `method` is named and called as a client's: a body-returning method of
    `LiveApisClient`, which takes keywords alone, or `request(method, path)`."""
    arguments = method.args
    names = [argument.arg for argument in arguments.args]
    if method.name == "request":
        return names[1:3] == ["method", "path"]
    keywords = bool(arguments.kwonlyargs or arguments.kwarg)
    return method.name in _BODIES and len(names) <= 1 and keywords


def _checked(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if any(_called(node) == "checked_body" for node in ast.walk(method) if _is_call(node)):
        return True
    returned = [node.value for node in ast.walk(method) if isinstance(node, ast.Return)]
    return all(value is None or "super" in ast.unparse(value) for value in returned)


def _is_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call)


def unchecked_stand_ins(root: Path) -> list[str]:
    """Each stand-in for a client under `root`'s suite trees whose bodies go unchecked: a
    class's method as `<file>: <class>.<method>`, or a method given to a `SimpleNamespace` as
    `<file>: SimpleNamespace.<method>`."""
    found = []
    for relative, module in _modules(root, _SUITES):
        for node in ast.walk(module):
            if isinstance(node, ast.ClassDef):
                found += [
                    f"{relative}: {node.name}.{method.name}"
                    for method in node.body
                    if isinstance(method, ast.FunctionDef | ast.AsyncFunctionDef)
                    and _stands_in(method)
                    and not _checked(method)
                ]
            elif isinstance(node, ast.Call) and _called(node) == "SimpleNamespace":
                found += [
                    f"{relative}: SimpleNamespace.{keyword.arg}"
                    for keyword in node.keywords
                    if keyword.arg in _BODIES
                ]
    return found


def test_the_check_covers_every_client_of_dfo_apis() -> None:
    assert unlisted_clients(_WORKSPACE) == []


def test_no_suite_goes_round_the_check_unless_allowed() -> None:
    found = patched_clients(_WORKSPACE) + unchecked_stand_ins(_WORKSPACE)
    assert sorted(found) == sorted(_ALLOWED)
    assert all(reason.strip() for reason in _ALLOWED.values())


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("monkeypatch.setattr(UpstreamClient, 'request', fake)\n", ["UpstreamClient.request"]),
        ("patch.setattr(client.RunnerClient, '_send', fake)\n", ["RunnerClient._send"]),
        (
            "patch.setattr('common.apis.client.LiveApisClient._send', fake)\n",
            ["LiveApisClient._send"],
        ),
        ("PlatformAssembler._attempt = fake\n", ["PlatformAssembler._attempt"]),
        ("patch.setattr(server, 'PlatformAssembler', Stub)\n", []),
    ],
    ids=["class", "through-a-module", "dotted-string", "assigned", "class-replaced"],
)
def test_the_sweep_finds_a_method_patched_on_a_clients_class(
    tmp_path: Path, source: str, found: list[str]
) -> None:
    assert patched_clients(_planted(tmp_path, "tests", source)) == [
        f"services/demo/tests/planted.py: {entry}" for entry in found
    ]


@pytest.mark.parametrize(
    ("source", "found"),
    [
        (
            "class Apis:\n    async def describe_dataset(self, *, dataset_id):\n"
            "        return {'parts': []}\n",
            ["Apis.describe_dataset"],
        ),
        (
            "class Apis:\n    async def describe_dataset(self, *, dataset_id):\n"
            "        return checked_body('POST', '/v2/search/resolve', 200, {})\n",
            [],
        ),
        (
            "class Apis:\n    async def describe_dataset(self, **_):\n"
            "        raise OSError('down')\n",
            [],
        ),
        (
            "class Upstream:\n    async def request(self, method, path, **_):\n"
            "        return reply\n",
            ["Upstream.request"],
        ),
        (
            "client = SimpleNamespace(describe_dataset=fake)\n",
            ["SimpleNamespace.describe_dataset"],
        ),
        ("class Console:\n    def render(self, console):\n        return ''\n", []),
    ],
    ids=["unchecked", "checked", "raises", "request", "namespace", "not-a-stand-in"],
)
def test_the_sweep_finds_an_unchecked_stand_in(
    tmp_path: Path, source: str, found: list[str]
) -> None:
    assert unchecked_stand_ins(_planted(tmp_path, "tests", source)) == [
        f"services/demo/tests/planted.py: {entry}" for entry in found
    ]


def test_the_sweep_finds_a_client_the_check_does_not_cover(tmp_path: Path) -> None:
    source = (
        "class NewClient:\n    def __init__(self, url):\n"
        "        self._client = httpx2.AsyncClient(base_url=url)\n"
    )
    assert unlisted_clients(_planted(tmp_path, "src", source)) == ["services/demo/src/planted.py:3"]


def _planted(root: Path, tree: str, source: str) -> Path:
    planted = root / "services/demo" / tree / "planted.py"
    planted.parent.mkdir(parents=True)
    planted.write_text(source)
    return root
