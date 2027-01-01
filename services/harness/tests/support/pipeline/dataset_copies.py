"""Recorded planner-entry surfaces that also store the route 5 copies a recording lacks, for tests
that change what admission asks route 5 for.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from typing import Any

import httpx2
import rfc8785
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from evals.planner_entry import entry
from harness.pipeline.surface.tool_surface import ToolCallResult


def with_party_totals_kept(recording: Mapping[str, Any]) -> dict[str, Any]:
    """`recording`, copied, with every `/v2` definition that leaves a role open stating
    `"party_totals": "kept"`, as one imported from version 1 does.
    """
    held = copy.deepcopy(dict(recording))

    def kept(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                kept(item)
        elif isinstance(value, dict):
            if value.get("identity_version") == 2 and value.get("open_roles"):
                value["party_totals"] = "kept"
            for item in value.values():
                kept(item)

    kept(held)
    return held


def _moved(value: Any, base: str, copy_id: str) -> Any:
    return json.loads(json.dumps(value).replace(base, copy_id))


class CopyingSurface(entry.RecordedSurface):
    """A recorded surface on which route 5 stores a copy for any edit of a base whose definition the
    recording has.

    Each member the edit's `set` names replaces the base's whole. Route 4 describes the copy as it
    describes the base. `copies` maps each copy's id to its base's.
    """

    def __init__(self, recording: Mapping[str, Any]) -> None:
        super().__init__(recording.get("tools") or {})
        self._recorded: Mapping[str, Any] = recording.get("tools") or {}
        self._described: Mapping[str, Any] = (recording.get("translation") or {}).get("calls") or {}
        self._served: dict[str, dict[str, Any]] = {}
        self.copies: dict[str, str] = {}

    @classmethod
    def from_searches(cls, recording: Mapping[str, Any]) -> CopyingSurface:
        tools: dict[str, Any] = {}
        described: dict[str, Any] = {}
        for search in recording.get("searches") or ():
            tools.update(search.get("apis") or {})
            answer = search["answer"]
            if len(parts := answer["parts"]) == 1 and parts[0].get("status") == "definite":
                key = entry.surface_key(
                    "resolve_definition", {"spec_id": parts[0]["dataset"]["id"]}
                )
                described[key] = {"meta": {SEARCH_ANSWER_META_KEY: answer}}
        return cls({"tools": tools, "translation": {"calls": described}})

    async def apis_exchange(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path + (f"?{request.url.query.decode()}" if request.url.query else "")
        body = json.loads(request.content) if request.content else None
        key = entry.apis_key(request.method, path, body)
        if key not in self._recorded and request.method == "POST" and path == "/v2/datasets":
            self._store(body)
        if (answer := self._served.get(key)) is not None:
            headers = {"location": answer["location"]} if answer.get("location") else None
            return httpx2.Response(answer["status"], json=answer["body"], headers=headers)
        return await super().apis_exchange(request)

    def _store(self, edit: Any) -> None:
        if not isinstance(edit, dict) or set(edit) != {"base", "set"}:
            return
        base = edit["base"]
        held = self._recorded.get(entry.apis_key("GET", f"/v2/datasets/{base}", None))
        described = self._described.get(entry.surface_key("resolve_definition", {"spec_id": base}))
        if held is None or described is None:
            return
        copy_id = "spec_" + hashlib.sha256(rfc8785.dumps(edit)).hexdigest()[:32]
        definition = _moved(
            {**held["body"], "definition": {**held["body"]["definition"], **edit["set"]}},
            base,
            copy_id,
        )
        answer = described["meta"][SEARCH_ANSWER_META_KEY]
        self._served.update(
            {
                entry.apis_key("POST", "/v2/datasets", edit): {
                    "status": 201,
                    "body": definition,
                    "location": f"/v2/datasets/{copy_id}",
                },
                entry.apis_key("GET", f"/v2/datasets/{copy_id}", None): {
                    "status": 200,
                    "body": definition,
                },
                entry.apis_key("POST", "/v2/search/resolve", {"base": copy_id}): {
                    "status": 200,
                    "body": _moved(answer, base, copy_id),
                },
            }
        )
        self.copies[copy_id] = base


class CopyingTranslation(entry.TranslationCalls):
    def __init__(self, held: Mapping[str, Any], *, surface: CopyingSurface, **kwargs: Any) -> None:
        super().__init__(held, **kwargs)
        self._surface = surface
        self._held_calls: Mapping[str, Any] = held.get("calls") or {}

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        spec_id = arguments.get("spec_id")
        base = self._surface.copies.get(spec_id) if isinstance(spec_id, str) else None
        if op == "resolve_definition" and base is not None and set(arguments) == {"spec_id"}:
            recorded = self._held_calls.get(entry.surface_key(op, {"spec_id": base}))
            if recorded is not None:
                assert isinstance(spec_id, str)
                return ToolCallResult.model_validate(_moved(recorded, base, spec_id))
        return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
