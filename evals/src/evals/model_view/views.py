"""What each host's model reads of a tool result, from one rule table."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from evals.model_view.normalise import Placeholders
from evals.model_view.record import Call

type Reads = Literal["content", "content_and_structured", "structured_replaces_text"]


@dataclass(frozen=True, kw_only=True)
class HostRule:
    """How one host hands a tool result to its model. `verified` says it was measured on the host."""

    host: str
    reads: Reads
    basis: str
    verified: bool


HOST_RULES = (
    HostRule(
        host="claude.ai",
        reads="content",
        basis=(
            "screenshots of a Claude.ai session over /mcp/: the model reads text blocks, "
            "resource links and the chart's JSON text block"
        ),
        verified=True,
    ),
    HostRule(
        host="chatgpt",
        reads="content_and_structured",
        basis=(
            "measured with request logging: ChatGPT's model reads structuredContent in "
            "full, and _meta reaches only the view"
        ),
        verified=True,
    ),
    HostRule(
        host="claude-code",
        reads="structured_replaces_text",
        basis=(
            "measured on Claude Code 2.1.337 from the tool_result blocks its stream-json "
            "output hands the model: structuredContent replaces every text block, images "
            "stay with a saved-path note, and each resource link becomes one text line"
        ),
        verified=True,
    ),
)


def block_text(block: dict[str, Any]) -> str:
    """Any kind but text reads as a bracketed line naming its fields, then its text if it has one."""
    kind = block.get("type")
    if kind == "text":
        return str(block.get("text", ""))
    if kind == "resource_link":
        head = _bracket("resource_link", block, ("name", "title", "uri", "mimeType", "size"))
        description = block.get("description")
        return f"{head}\n{description}" if description else head
    if kind in ("image", "audio"):
        return _bracket(kind, block, ("mimeType", "bytes"))
    if kind == "resource":
        resource = block.get("resource", {})
        head = _bracket("resource", resource, ("uri", "mimeType"))
        if "text" in resource:
            return f"{head}\n{resource['text']}"
        return f"{head}\n<blob, {len(resource.get('blob', ''))} base64 chars>"
    return _bracket(str(kind), block, ())


def model_view(call: Call, rule: HostRule, *, placeholders: Placeholders | None = None) -> str:
    if call.status == "not_run":
        return f"[not run: {call.error}]"
    if call.status == "protocol_error":
        return f"[protocol error: {call.error}]"
    content = [block_text(block) for block in call.content]
    structured = call.structured_content
    if placeholders is not None and structured is not None:
        structured = placeholders.data(structured)
    if rule.reads == "structured_replaces_text":
        parts = claude_code_view(call.content, structured)
    elif rule.reads == "content_and_structured" and structured is not None:
        parts = [*content, f"[structuredContent]\n{_json(structured)}"]
    else:
        parts = content
    text = "\n\n".join(parts)
    return placeholders.text(text) if placeholders is not None else text


def claude_code_view(content: list[dict[str, Any]], structured: Any) -> list[str]:
    """With `structured`, Claude Code drops the text blocks and adds a note after each image naming
    the file it saved the image to.
    """
    if structured is not None:
        parts: list[str] = []
        for block in content:
            if block.get("type") == "image":
                parts += [block_text(block), "[Image: source: <saved path>]"]
        return [*parts, json.dumps(structured, ensure_ascii=False, separators=(",", ":"))]
    parts = []
    for block in content:
        if block.get("type") == "resource_link":
            parts.append(
                f"[Resource link: {block.get('name')}] {block.get('uri')} "
                f"({block.get('description', '')})"
            )
        else:
            parts.append(block_text(block))
    return parts


def content_text(call: Call) -> str:
    return "\n".join(str(b.get("text", "")) for b in call.content if b.get("type") == "text")


def _bracket(kind: str, fields: dict[str, Any], keys: tuple[str, ...]) -> str:
    named = " ".join(f"{key}={fields[key]}" for key in keys if fields.get(key) is not None)
    return f"[{kind} {named}]" if named else f"[{kind}]"


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True)
