from __future__ import annotations

from types import SimpleNamespace

import httpx2
import pytest
from common.service import auth as auth_module
from common.service.auth import BearerTokenVerifier, apply_gate, bearer_token, reset
from fastmcp import FastMCP


def test_bearer_token_is_none_before_anything_resolves() -> None:
    assert bearer_token() is None


async def test_verify_token_rejects_everything_before_apply_gate_runs() -> None:
    """The default fails closed: a server built with no `apply_gate` call yet is locked."""
    verifier = BearerTokenVerifier()

    assert await verifier.verify_token("anything") is None


async def test_apply_gate_with_a_configured_token_accepts_exactly_that_token() -> None:
    mcp = SimpleNamespace(auth="unused")

    apply_gate(mcp, token="s3cret", disabled=False)

    assert bearer_token() == "s3cret"
    verifier = BearerTokenVerifier()
    assert await verifier.verify_token("s3cret") is not None
    assert await verifier.verify_token("wrong") is None
    # A prior disabled call on the same object must not leave it open.
    assert isinstance(mcp.auth, BearerTokenVerifier)


async def test_apply_gate_with_no_token_mints_one() -> None:
    mcp = SimpleNamespace(auth="unused")

    apply_gate(mcp, token=None, disabled=False)

    minted = bearer_token()
    assert minted is not None
    verifier = BearerTokenVerifier()
    assert await verifier.verify_token(minted) is not None


def test_apply_gate_disabled_clears_auth_and_bearer_token() -> None:
    mcp = SimpleNamespace(auth="unused")

    apply_gate(mcp, token=None, disabled=True)

    assert mcp.auth is None
    assert bearer_token() is None


def test_apply_gate_first_call_wins() -> None:
    first = SimpleNamespace(auth="unused")
    second = SimpleNamespace(auth="unused")

    apply_gate(first, token="first-token", disabled=False)
    apply_gate(second, token="second-token", disabled=False)

    assert bearer_token() == "first-token"


@pytest.mark.parametrize("bad_token", ["", "s3cretx", "S3cret"])
async def test_verify_token_is_exact(bad_token: str) -> None:
    mcp = SimpleNamespace(auth="unused")
    apply_gate(mcp, token="s3cret", disabled=False)

    assert await BearerTokenVerifier().verify_token(bad_token) is None


def test_apply_gate_warns_when_no_token_is_given_on_a_cloud_run_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("K_SERVICE", "data-mcp")
    warnings: list[str] = []
    monkeypatch.setattr(
        auth_module.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    mcp = SimpleNamespace(auth="unused")

    apply_gate(mcp, token=None, disabled=False)

    minted = bearer_token()
    assert minted is not None
    assert any("MCP_API_TOKEN" in w and "data-mcp" in w for w in warnings)
    assert not any(minted in w for w in warnings)


@pytest.mark.parametrize(
    ("k_service", "token"),
    [("data-mcp", "s3cret"), (None, None)],
    ids=["token-given-on-cloud-run", "no-token-off-cloud-run"],
)
def test_apply_gate_does_not_warn_unless_a_cloud_run_instance_has_no_token(
    monkeypatch: pytest.MonkeyPatch, k_service: str | None, token: str | None
) -> None:
    if k_service is None:
        monkeypatch.delenv("K_SERVICE", raising=False)
    else:
        monkeypatch.setenv("K_SERVICE", k_service)
    warnings: list[str] = []
    monkeypatch.setattr(
        auth_module.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    mcp = SimpleNamespace(auth="unused")

    apply_gate(mcp, token=token, disabled=False)

    assert warnings == []


async def test_apply_gate_restores_the_gate_after_a_disabled_reset_re_enabled_cycle() -> None:
    """A stand-in cannot show `RequireAuthMiddleware`, whose absence would leave a later, enabled
    server open.
    """
    mcp = FastMCP("gate-restore-test", auth=BearerTokenVerifier())
    apply_gate(mcp, token=None, disabled=True)
    reset()

    apply_gate(mcp, token="s3cret", disabled=False)

    app = mcp.http_app(transport="streamable-http")
    initialize_request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "unauthenticated-probe", "version": "0.0"},
        },
    }
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        # `Accept` has to name both types, or fastmcp's transport answers 406 before
        # `RequireAuthMiddleware` runs.
        response = await client.post(
            "/mcp",
            json=initialize_request,
            headers={"Accept": "application/json, text/event-stream"},
        )

    assert response.status_code == 401
