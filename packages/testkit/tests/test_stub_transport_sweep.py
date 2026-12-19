"""Every stub reply the suites serve goes through `testkit.stub_transport.StubTransport`, so
each reply to a dfo-apis contract path is held to the pinned contract.

`stray_servers` scans the suites' Python files (the tests, testkit and the evals package) for
another way of serving a reply: a `MockTransport` built directly, a transport class of its
own, `respx`, or a client's or transport's send method patched. `_ALLOWED` names the files
that do so on purpose, each with its reason.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_WORKSPACE = Path(__file__).resolve().parents[3]
# The trees the suites' doubles live in.
_TREES = (
    "packages/*/tests",
    "services/*/tests",
    "evals/tests",
    "packages/testkit/src",
    "evals/src",
)
_SERVERS = {
    # dfo-ai's clients all send through httpx2; an httpx `MockTransport` serves a
    # third-party SDK built on httpx, such as google-genai, and no dfo-apis reply.
    "MockTransport built directly": re.compile(r"(?<!httpx\.)\bMockTransport\("),
    "a transport class of its own": re.compile(
        r"^\s*(async\s+)?def handle(_async)?_request\(", re.M
    ),
    "respx": re.compile(r"\brespx\b"),
    "a send method patched": re.compile(
        r"setattr\(\s*[\w.]*(Client|Transport)\w*\s*,\s*[\"'](request|send|_send|handle_request|"
        r"handle_async_request)[\"']"
    ),
}
_ALLOWED = {
    "packages/testkit/src/testkit/stub_transport.py: a transport class of its own": (
        "the transport itself"
    ),
    "services/harness/tests/support/cards/chart_parity_platform.py: a send method patched": (
        "replays recorded replies by patching httpx2.AsyncHTTPTransport, and holds each to "
        "the contract with check_reply"
    ),
    "services/data-mcp/tests/upstream/test_nodes.py: a send method patched": (
        "a spy that records the route the client names and calls the real method"
    ),
    "services/harness/tests/public_mcp/test_combined.py: a transport class of its own": (
        "routes each request to one of dfo-ai's own ASGI apps, which serve no dfo-apis reply"
    ),
}


def stray_servers(root: Path, allowed: dict[str, str]) -> list[str]:
    """Each file under `root`'s suite trees that serves replies another way, as
    `<file>: <how>`, less those `allowed` names."""
    found = []
    for tree in _TREES:
        for path in sorted(root.glob(f"{tree}/**/*.py")):
            relative = path.relative_to(root).as_posix()
            if path.name == Path(__file__).name or "/.venv/" in relative:
                continue
            text = path.read_text()
            found += [
                f"{relative}: {how}"
                for how, rx in _SERVERS.items()
                if rx.search(text) and f"{relative}: {how}" not in allowed
            ]
    return found


def test_every_stub_reply_goes_through_the_stub_transport() -> None:
    assert stray_servers(_WORKSPACE, _ALLOWED) == []


def test_each_allowed_server_is_still_there_and_names_its_reason() -> None:
    every = stray_servers(_WORKSPACE, {})
    for entry, reason in _ALLOWED.items():
        assert entry in every, entry
        assert reason.strip(), entry


@pytest.mark.parametrize(
    ("source", "how"),
    [
        ("transport = httpx2.MockTransport(handler)\n", "MockTransport built directly"),
        (
            "from httpx2 import MockTransport\nt = MockTransport(handler)\n",
            "MockTransport built directly",
        ),
        (
            "class Wire(httpx2.AsyncBaseTransport):\n    async def handle_async_request(self, r):\n",
            "a transport class of its own",
        ),
        ("import respx\n", "respx"),
        (
            'monkeypatch.setattr(UpstreamClient, "request", fake)\n',
            "a send method patched",
        ),
        (
            'monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", send)\n',
            "a send method patched",
        ),
    ],
)
def test_the_sweep_finds_each_other_server(tmp_path: Path, source: str, how: str) -> None:
    planted = tmp_path / "services/demo/tests/test_demo.py"
    planted.parent.mkdir(parents=True)
    planted.write_text(source)
    (tmp_path / "services/demo/tests/test_clean.py").write_text(
        "transport = StubTransport(handler)\ngemini = httpx.MockTransport(handler)\n"
    )
    assert stray_servers(tmp_path, {}) == [f"services/demo/tests/test_demo.py: {how}"]
