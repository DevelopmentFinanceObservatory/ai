"""Every reply dfo-ai's four dfo-apis clients receive is held to the pinned contract
(`testkit.apis_clients`), however a test serves it.

Three ways past that check are found in source. `unlisted_clients` finds a module that builds
an HTTP client for dfo-apis the root `conftest.py` does not name. `patched_clients` finds a
method of a client patched on its class. `unchecked_stand_ins` finds a class or namespace
standing in for any of the four, or a subclass of one, that answers bodies no transport
served, unless it holds them to the contract itself (`testkit.stub_transport.checked_body`).
`_ALLOWED` and `_OTHER_CLIENTS` name the ones that do so on purpose, each with its reason.

A stand-in is told by the names and leading parameters of its methods. One that renames them,
and a replaced function that calls a client, are not found. Nor is a module that takes its
base URL as a parameter and passes it to a client in no `base_url` keyword.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import inspect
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
from testkit.apis_clients import only_v2_apis_requests
from testkit.refusals import taken_refusals
from testkit.stub_transport import AUDIT_ENV, REPORT_ENV, off_contract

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
_SOURCES = ("packages/*/src", "services/*/src", "evals/src")
_PLATFORM_RESULTS = (
    "answers what `PlatformAssembler` makes of a reply (`WriteReply`, `Refusal`, a frame view, "
    "a release document or a version 1 component), a shape the contract does not describe"
)
# Each stand-in for `PlatformAssembler`, by its file, with the methods it answers.
_PLATFORMS = {
    "services/harness/tests/public_mcp/server/test_parent.py": {
        "_HoldingPlatform": ("get_component", "get_frame_view"),
    },
    "services/harness/tests/public_mcp/test_combined.py": {
        "_Platform": ("get_component", "get_frame_view"),
        "_Refusing": ("create_component",),
        "_Viewing": ("get_frame_view",),
    },
    "services/harness/tests/support/public_mcp/public_mcp_server.py": {
        "RecordedPlatform": ("release",),
        "StubPlatform": ("create_component", "get_component", "release", "revise_component"),
    },
    "services/presentation-mcp/tests/assembler/test_contract.py": {
        "_EchoAssembler": (
            "create_component",
            "get_component",
            "get_frame_view",
            "release",
            "revise_component",
        ),
    },
    "services/presentation-mcp/tests/support/stub_assembler.py": {
        "StubAssembler": (
            "create_component",
            "get_component",
            "get_frame_view",
            "release",
            "revise_component",
        ),
    },
    "services/presentation-mcp/tests/test_server.py": {
        "_EnvelopelessAssembler": ("create_component",),
        "_PeriodStatingAssembler": ("create_component", "revise_component"),
        "_RefusingAssembler": (
            "create_component",
            "get_component",
            "get_frame_view",
            "revise_component",
        ),
    },
}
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
    **{
        f"{file}: {name}.{method}": _PLATFORM_RESULTS
        for file, classes in _PLATFORMS.items()
        for name, methods in classes.items()
        for method in methods
    },
}
# Each module `unlisted_clients` finds whose replies need no check.
_OTHER_CLIENTS = {
    "evals/src/evals/planner_entry/live_surface.py": (
        "reads the /docs page of a live dfo-apis to tell whether it answers"
    ),
    "evals/src/evals/planner_entry/record.py": "records the replies of the live API it calls",
    "evals/src/evals/studio/orchestrator_scripted.py": "calls the harness app in process",
    "evals/src/evals/studio/run.py": "calls a running harness",
    "evals/src/evals/tools/ask.py": "calls a running harness",
    "packages/testkit/src/testkit/harness/studio_routes.py": "calls the harness app in process",
    "services/harness/src/harness/langfuse_export.py": "calls Langfuse",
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
    assert len(taken_refusals()) == 1


async def test_a_send_that_answers_no_reply_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_reply(*_: object, **__: object) -> dict[str, Any]:
        return {}

    client = _live()
    monkeypatch.setattr(client._client, "request", no_reply)
    with pytest.raises(AssertionError):
        await client.describe_dataset(dataset_id=_DATASET)
    assert len(taken_refusals()) == 1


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


@pytest.mark.parametrize("legacy_path", ["/api/skills", "/api/v1/skills"])
async def test_the_v2_request_guard_refuses_public_v1_before_sending(legacy_path: str) -> None:
    sent: list[str] = []
    internal_path = "/internal/graph/nodes"

    def reply(request: httpx2.Request) -> httpx2.Response:
        sent.append(request.url.path)
        return httpx2.Response(200, json={"mode": "batch", "items": []})

    async with _live(httpx2.MockTransport(reply)) as client:
        with only_v2_apis_requests() as paths:
            answer = await client.request("GET", internal_path, route=internal_path)
            assert answer.status_code == 200
            with pytest.raises(AssertionError, match="public v1 route"):
                await client.request("GET", legacy_path, route=legacy_path)

    assert sent == paths == [internal_path]
    assert taken_refusals() == [f"v2 flow sent GET to public v1 route {legacy_path}"]


def _modules(root: Path, trees: tuple[str, ...]) -> Iterator[tuple[str, ast.Module]]:
    for tree in trees:
        for path in sorted(root.glob(f"{tree}/**/*.py")):
            relative = path.relative_to(root).as_posix()
            if path != Path(__file__) and "/.venv/" not in relative:
                yield relative, ast.parse(path.read_text())


def _called(call: ast.Call) -> str:
    return getattr(call.func, "id", getattr(call.func, "attr", ""))


# The calls that build an HTTP client or send a request with none, by library.
_VERBS = frozenset({"request", "stream", "get", "post", "put", "patch", "delete", "head"})
_HTTP = {
    "httpx2": _VERBS | {"AsyncClient", "Client"},
    "httpx": _VERBS | {"AsyncClient", "Client"},
    "aiohttp": frozenset({"ClientSession", "request"}),
    "requests": _VERBS | {"Session"},
    "urllib.request": frozenset({"urlopen", "Request", "build_opener"}),
}
# The names a module reads dfo-apis' base URL by: the setting, its variable and the evals'
# checked reader of it.
_BASE_URL = frozenset({"dfo_apis_url", "DFO_APIS_URL", "apis_url"})


def _imports(module: ast.Module) -> dict[str, str]:
    """What each imported name of `module` stands for, as a dotted path."""
    names = {}
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.partition(".")[0]
                names[alias.asname or root] = alias.name if alias.asname else root
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return names


def _is_http(node: ast.expr, imports: dict[str, str]) -> bool:
    """Whether `node` names one of the calls in `_HTTP`."""
    root, dot, rest = ast.unparse(node).partition(".")
    library, _, name = (imports.get(root, "") + dot + rest).rpartition(".")
    return name in _HTTP.get(library, ())


def _reads_base_url(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return node.value == "DFO_APIS_URL"
    return getattr(node, "attr", getattr(node, "id", None)) in _BASE_URL


def unlisted_clients(root: Path) -> list[str]:
    """Each module under `root`'s source trees that builds an HTTP client, or subclasses one,
    and reads dfo-apis' base URL or passes a `base_url`. The `_client` a class in `_CLIENTS`
    sets on itself is the one the check covers, so it counts for neither."""
    found = []
    for relative, module in _modules(root, _SOURCES):
        imports = _imports(module)
        covered = {
            id(node.value)
            for owner in ast.walk(module)
            if isinstance(owner, ast.ClassDef) and owner.name in _NAMES
            for node in ast.walk(owner)
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "self._client"
        }
        built = [
            node
            for node in ast.walk(module)
            if isinstance(node, ast.Call)
            and id(node) not in covered
            and _is_http(node.func, imports)
        ]
        subclassed = any(
            _is_http(base, imports)
            for node in ast.walk(module)
            if isinstance(node, ast.ClassDef)
            for base in node.bases
        )
        by_base_url = any(keyword.arg == "base_url" for call in built for keyword in call.keywords)
        if by_base_url or (
            (built or subclassed) and any(_reads_base_url(node) for node in ast.walk(module))
        ):
            found.append(relative)
    return sorted(found)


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


# The public functions of a client that answer nothing dfo-apis sent.
_BODILESS = frozenset({"aclose", "public_url", "caller_headers"})


def _calls() -> dict[str, list[tuple[tuple[str, ...], bool]]]:
    """How each method of `_CLIENTS` that answers what dfo-apis sent is called: its
    positional parameters, and whether it takes keywords beside them."""
    calls: dict[str, list[tuple[tuple[str, ...], bool]]] = {}
    for client in _CLIENTS:
        for name, method in vars(client).items():
            if name.startswith("_") or name in _BODILESS or not inspect.isfunction(method):
                continue
            taken = list(inspect.signature(method).parameters.values())[1:]
            positional = tuple(p.name for p in taken if p.kind is p.POSITIONAL_OR_KEYWORD)
            calls.setdefault(name, []).append((positional, len(positional) < len(taken)))
    return calls


_CALLS = _calls()
# A namespace states no parameters, so the names any object has are left out of its sweep.
_NAMED = frozenset(_CALLS) - {"request", "get", "post"}


def _stands_in(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether `method` is named as a method of a client and takes a call to it: the same
    first positional parameters, or for a method of none, keywords alone or nothing."""
    arguments = method.args
    names = tuple(argument.arg for argument in (*arguments.posonlyargs, *arguments.args))[1:]
    keywords = bool(arguments.kwonlyargs or arguments.kwarg)
    for positional, takes_keywords in _CALLS.get(method.name, ()):
        if positional:
            stated = names[: len(positional)]
            fits = stated == positional[: len(stated)] if stated else bool(arguments.vararg)
        else:
            fits = not names and (keywords or not takes_keywords)
        if fits:
            return True
    return False


def _overrides(owner: ast.ClassDef, method: str) -> bool:
    """Whether `owner` subclasses a client by name and `method` replaces one of its own."""
    bases = {ast.unparse(base).rpartition(".")[2] for base in owner.bases}
    return any(
        client.__name__ in bases and inspect.isfunction(vars(client).get(method))
        for client in _CLIENTS
    ) and not (method.startswith("__") or method in _BODILESS)


def _checked(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if any(_called(node) == "checked_body" for node in ast.walk(method) if _is_call(node)):
        return True
    returned = [node.value for node in ast.walk(method) if isinstance(node, ast.Return | ast.Yield)]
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
                    and (_stands_in(method) or _overrides(node, method.name))
                    and not _checked(method)
                ]
            elif isinstance(node, ast.Call) and _called(node) == "SimpleNamespace":
                found += [
                    f"{relative}: SimpleNamespace.{keyword.arg}"
                    for keyword in node.keywords
                    if keyword.arg in _NAMED
                ]
    return found


def test_the_check_covers_every_client_of_dfo_apis() -> None:
    assert unlisted_clients(_WORKSPACE) == sorted(_OTHER_CLIENTS)
    assert all(reason.strip() for reason in _OTHER_CLIENTS.values())


def test_no_suite_goes_round_the_check_unless_allowed() -> None:
    found = patched_clients(_WORKSPACE) + unchecked_stand_ins(_WORKSPACE)
    assert set(found) == set(_ALLOWED)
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
        (
            "class Platform:\n    async def get_component(self, *, component_id, revision):\n"
            "        return {}\n    async def release(self):\n        return {}\n",
            ["Platform.get_component", "Platform.release"],
        ),
        (
            "class Runner:\n    async def get(self, path, **_):\n        return reply\n",
            ["Runner.get"],
        ),
        ("class Store:\n    async def get(self, spec_id):\n        return None\n", []),
        (
            "class Own(client.PlatformAssembler):\n    async def _attempt(self, call):\n"
            "        return reply\n",
            ["Own._attempt"],
        ),
        (
            "class Own(client.LiveApisClient):\n"
            "    async def _option_pages(self, dataset_id, query):\n        yield page, False\n",
            ["Own._option_pages"],
        ),
    ],
    ids=[
        "unchecked",
        "checked",
        "raises",
        "request",
        "namespace",
        "not-a-stand-in",
        "platform",
        "runner",
        "a-store",
        "subclass",
        "generator",
    ],
)
def test_the_sweep_finds_an_unchecked_stand_in(
    tmp_path: Path, source: str, found: list[str]
) -> None:
    assert unchecked_stand_ins(_planted(tmp_path, "tests", source)) == [
        f"services/demo/tests/planted.py: {entry}" for entry in found
    ]


@pytest.mark.parametrize(
    ("source", "found"),
    [
        (
            "import httpx2\nclass NewClient:\n    def __init__(self, url):\n"
            "        self._client = httpx2.AsyncClient(base_url=url)\n",
            True,
        ),
        (
            "import httpx2\nasync def read(settings):\n"
            "    async with httpx2.AsyncClient() as client:\n"
            "        return await client.get(f'{settings.dfo_apis_url}/v2/datasets')\n",
            True,
        ),
        (
            "from httpx2 import get as fetch\nimport os\n"
            "reply = fetch(os.environ['DFO_APIS_URL'])\n",
            True,
        ),
        (
            "import urllib.request\n"
            "reply = urllib.request.urlopen(settings.dfo_apis_url + '/v2')\n",
            True,
        ),
        (
            "import httpx2\nclass Own(httpx2.AsyncClient):\n    def __init__(self, s):\n"
            "        super().__init__(base_url=s.dfo_apis_url)\n",
            True,
        ),
        (
            "import httpx2\nclass RunnerClient:\n    def __init__(self, settings):\n"
            "        self._client = httpx2.AsyncClient(base_url=settings.dfo_apis_url)\n",
            False,
        ),
        (
            "import httpx2\nclass RunnerClient:\n    def __init__(self, settings):\n"
            "        self._other = httpx2.AsyncClient(base_url=settings.dfo_apis_url)\n",
            True,
        ),
        ("import httpx2\nclient = httpx2.AsyncClient(timeout=1.0)\n", False),
    ],
    ids=[
        "base-url",
        "setting-in-the-path",
        "aliased-call",
        "another-library",
        "subclass",
        "listed",
        "second-client-of-a-listed-class",
        "another-service",
    ],
)
def test_the_sweep_finds_a_client_the_check_does_not_cover(
    tmp_path: Path, source: str, found: bool
) -> None:
    assert unlisted_clients(_planted(tmp_path, "src", source)) == (
        ["services/demo/src/planted.py"] if found else []
    )


def _planted(root: Path, tree: str, source: str) -> Path:
    planted = root / "services/demo" / tree / "planted.py"
    planted.parent.mkdir(parents=True)
    planted.write_text(source)
    return root
