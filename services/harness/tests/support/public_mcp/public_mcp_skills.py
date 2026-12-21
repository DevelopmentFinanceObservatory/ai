"""A Skills API stand-in and the Skills over MCP request the public MCP tests send."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import httpx2
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.skills.extension import SkillsGetParams, SkillsListParams
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from fastmcp import Client
from mcp import types as mt
from pydantic import BaseModel, ConfigDict
from testkit.stub_transport import StubTransport

SKILL_MD = "---\nname: oda-concepts\ndescription: Core ODA concepts.\n---\n\n# ODA concepts\n"
SKILL_MAX_AGE_S = 300


# `oda-guide`'s SKILL.md, whose quoted mark parses to the Skills API's string.
ADVERTISED_MD = (
    "---\nname: oda-guide\ndescription: Core ODA concepts.\n"
    'metadata:\n  dfo-advertised: "true"\n---\n\n# DFO\n'
)
SKILL_REFERENCE = "references/flows.md"
SKILL_REFERENCE_MD = "# Flows\n\nGrant equivalents count loans.\n"
ADVERTISED = {"metadata": {"dfo-advertised": "true"}}


def skill_entry(
    skill_id: str, *, attached: bool = True, excluded: bool = False, advertised: bool = False
) -> dict[str, Any]:
    """One Skills API list entry, whose manifest holds `SKILL.md` and one reference,
    and whose `frontmatter_text` is the front matter of the `SKILL.md` its door serves."""
    skill_md = ADVERTISED_MD if skill_id == "oda-guide" else SKILL_MD
    return {
        "id": skill_id,
        "frontmatter_text": skill_md.split("\n\n", 1)[0] + "\n",
        "frontmatter": {
            "name": skill_id,
            "description": "Core ODA concepts.",
            **(ADVERTISED if advertised else {}),
        },
        "attached": attached,
        "excluded": excluded,
        "resources": [
            {
                "path": path,
                "size": len(text.encode()),
                "digest": "sha256:" + digit * 64,
                "media_type": "text/markdown",
            }
            for path, text, digit in (
                ("SKILL.md", SKILL_MD, "a"),
                (SKILL_REFERENCE, SKILL_REFERENCE_MD, "b"),
            )
        ],
    }


# `oda-guide` alone is advertised. `oda-concepts`, attached and readable, is not. The
# parent serves its own `dfo` skill beside them.
SKILL_CATALOGUE = [
    skill_entry("oda-guide", attached=False, advertised=True),
    skill_entry("dfo-faq", attached=False),
    skill_entry("oda-channels", excluded=True),
    skill_entry("oda-concepts"),
]


def skills_api(request: httpx2.Request) -> httpx2.Response:
    """A Skills API serving `SKILL_CATALOGUE`, whose `oda-concepts` reads in full
    and whose `oda-guide` answers its skill door."""
    cache = {"cache-control": f"public, max-age={SKILL_MAX_AGE_S}"}
    path = request.url.path
    if path == "/api/skills":
        return httpx2.Response(200, json={"skills": SKILL_CATALOGUE, "warnings": []}, headers=cache)
    skill_doors = {
        "/api/skills/oda-concepts": {**skill_entry("oda-concepts"), "content_text": SKILL_MD},
        "/api/skills/oda-guide": {
            **skill_entry("oda-guide", attached=False, advertised=True),
            "content_text": ADVERTISED_MD,
        },
    }
    if path in skill_doors:
        return httpx2.Response(200, json=skill_doors[path], headers=cache)
    files = dict(zip(("SKILL.md", SKILL_REFERENCE), (SKILL_MD, SKILL_REFERENCE_MD), strict=True))
    for index, (file_path, text) in enumerate(files.items()):
        if path == f"/api/skills/oda-concepts/resources/{file_path}":
            body = {
                "skill_id": "oda-concepts",
                **skill_entry("oda-concepts")["resources"][index],
                "content_text": text,
            }
            return httpx2.Response(200, json=body, headers=cache)
    if path == "/api/skills/healthz":
        return httpx2.Response(200, json={"status": "ok"})
    if path.startswith("/api/skills/oda-concepts/resources/"):
        return skills_refusal(404, "skill_resource_not_found")
    return skills_refusal(404, "skill_not_found")


def skills_refusal(status: int, code: str) -> httpx2.Response:
    return httpx2.Response(
        status,
        json={"code": code, "title": "refused", "detail": "because", "retryable": status >= 500},
        headers={"content-type": "application/problem+json"},
    )


def skills_unmounted(request: httpx2.Request) -> httpx2.Response:
    del request
    return skills_refusal(404, "not_found")


def skills_building(request: httpx2.Request) -> httpx2.Response:
    del request
    return skills_refusal(503, "service_unavailable")


@contextmanager
def skills_upstream(handler: Callable[[httpx2.Request], httpx2.Response]) -> Iterator[None]:
    """data-mcp's upstream client, answering through `handler`."""
    client_holder.set_client(
        UpstreamClient(
            settings=DataMcpSettings(),
            transport=StubTransport(handler, apis=DataMcpSettings().dfo_apis_url),
        )
    )
    try:
        yield
    finally:
        client_holder.set_client(None)


class _AnyResult(BaseModel):
    """Any result, every field kept as sent."""

    model_config = ConfigDict(extra="allow")


async def extension_request(client: Client, method: str, **params: Any) -> dict[str, Any]:
    """`method` sent as its SEP-2640 params model, without the result's `_meta`."""
    params_type = SkillsGetParams if method == "skills/get" else SkillsListParams
    result = await client.session.send_request(
        mt.Request(method=method, params=params_type.model_validate(params)),
        _AnyResult,
    )
    return {key: value for key, value in (result.model_extra or {}).items() if key != "_meta"}
