from __future__ import annotations

import json
from typing import Any

import httpx2
from common.apis.auth import AuthProvider
from data_mcp.server import mcp
from data_mcp.skills.client import frontmatter_block
from data_mcp.upstream import holder as client_holder
from fastmcp import Client
from fastmcp.client.client import CallToolResult

from .skill_bundle import (
    REFERENCES,
    SKILL_ID,
    SKILL_MD,
    digest_of,
    refusal_of,  # noqa: F401 -- the version 1 tests read it here
)
from .upstream_client import SyncHandler, _client, _problem_body

MAX_AGE_S = 120
CACHE_CONTROL = {"cache-control": f"public, max-age={MAX_AGE_S}"}


def _manifest_entry(path: str, text: str) -> dict[str, Any]:
    return {
        "path": path,
        "size": len(text.encode()),
        "digest": digest_of(text),
        "media_type": "text/markdown",
    }


def skill_body(
    *, content_text: str = SKILL_MD, references: dict[str, str] | None = None
) -> dict[str, Any]:
    files = REFERENCES if references is None else references
    return {
        "id": SKILL_ID,
        "name": SKILL_ID,
        "description": "Core ODA concepts: grant equivalents.",
        "frontmatter": {
            "name": SKILL_ID,
            "description": "Core ODA concepts: grant equivalents.",
            "version": "1.10",
        },
        "content_version": "sha256:" + "c" * 64,
        "url": f"https://github.com/DevelopmentFinanceObservatory/skills/tree/main/skills/{SKILL_ID}",
        "attached": True,
        "excluded": False,
        "statvar_count": 4695,
        "statvar_count_truncated": False,
        "warnings": [],
        "content_text": content_text,
        "resources": [
            _manifest_entry("SKILL.md", content_text),
            *(_manifest_entry(path, text) for path, text in sorted(files.items())),
        ],
    }


def list_entry(
    *,
    skill_id: str = SKILL_ID,
    attached: bool = True,
    excluded: bool = False,
    advertised: bool = False,
    metadata: object = None,
) -> dict[str, Any]:
    """The skill door's body without `content_text`."""
    if advertised and metadata is not None:
        raise ValueError("list_entry takes `advertised` or `metadata`, not both")
    entry = {key: value for key, value in skill_body().items() if key != "content_text"}
    frontmatter = {**entry["frontmatter"], "name": skill_id}
    if advertised:
        frontmatter["metadata"] = {"dfo-advertised": "true"}
    elif metadata is not None:
        frontmatter["metadata"] = metadata
    return {
        **entry,
        "id": skill_id,
        "name": skill_id,
        "frontmatter": frontmatter,
        "attached": attached,
        "excluded": excluded,
    }


def _skill_md_of(entry: dict[str, Any]) -> str:
    lines = "".join(f"{key}: {json.dumps(value)}\n" for key, value in entry["frontmatter"].items())
    return f"---\n{lines}---\n\n# {entry['id']}\n"


def _served_entry(entry: dict[str, Any]) -> dict[str, Any]:
    text = _skill_md_of(entry)
    others = [file for file in entry["resources"] if file["path"] != "SKILL.md"]
    return {
        **entry,
        "content_text": text,
        "resources": [_manifest_entry("SKILL.md", text), *others],
    }


def _list_door_entry(entry: dict[str, Any], doors: dict[str, dict[str, Any]]) -> dict[str, Any]:
    door = doors[f"/api/skills/{entry['id']}"]
    return {
        "frontmatter_text": frontmatter_block(door["content_text"]),
        **entry,
        "resources": [door["resources"][0], *entry["resources"][1:]],
    }


def file_body(path: str, text: str) -> dict[str, Any]:
    return {"skill_id": SKILL_ID, **_manifest_entry(path, text), "content_text": text}


def serving_skill(
    *,
    content_text: str = SKILL_MD,
    references: dict[str, str] | None = None,
    requests: list[httpx2.Request] | None = None,
    catalogue: list[dict[str, Any]] | None = None,
) -> SyncHandler:
    """The skill door answers any other catalogue entry with a `SKILL.md` stating its front matter
    as quoted strings.
    """
    files = {"SKILL.md": content_text, **(REFERENCES if references is None else references)}
    prefix = f"/api/skills/{SKILL_ID}"

    listed = [list_entry()] if catalogue is None else catalogue
    doors = {
        **{f"/api/skills/{entry['id']}": _served_entry(entry) for entry in listed},
        prefix: skill_body(content_text=content_text, references=references),
    }
    bodies = {
        "/api/skills/healthz": {"status": "ok"},
        "/api/skills": {
            "skills": [_list_door_entry(entry, doors) for entry in listed],
            "warnings": [],
        },
        **doors,
        **{f"{prefix}/resources/{path}": file_body(path, text) for path, text in files.items()},
    }

    def handler(request: httpx2.Request) -> httpx2.Response:
        if requests is not None:
            requests.append(request)
        path = request.url.path
        if path in bodies:
            return httpx2.Response(200, json=bodies[path], headers=CACHE_CONTROL)
        if path.startswith(f"{prefix}/resources/"):
            return refusal(404, "skill_resource_not_found")
        if path.startswith("/api/skills/"):
            return refusal(404, "skill_not_found")
        return refusal(404, "not_found")

    return handler


def refusal(status: int, code: str) -> httpx2.Response:
    return httpx2.Response(status, content=_problem_body(code=code, retryable=False))


def refusing(status: int, code: str) -> SyncHandler:
    return lambda _request: refusal(status, code)


async def call_tool(
    handler: SyncHandler, tool: str, arguments: dict[str, Any], *, auth: AuthProvider | None = None
) -> CallToolResult:
    async with _client(handler, auth=auth) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            return await client.call_tool(tool, arguments, raise_on_error=False)
