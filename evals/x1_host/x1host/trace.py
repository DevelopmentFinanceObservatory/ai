"""One host run: the MCP calls a model made, what came back and what it answered.

Both host adapters fill the same `CaseTrace`, so scoring and the decision read one
shape whatever the model family.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from functools import cache
from typing import Any, Self

import tiktoken

CLIENT_NAME = "dfo-study-client"
CLIENT_VERSION = "0.2.0"
MAX_CALLS = 25
REFUSAL_META_KEY = "org.one.dfo/refusal"

_TRAILING_ENVELOPE = re.compile(r"\n(\{\"code\":.*\})\s*$", re.DOTALL)


def user_agent(host: str) -> str:
    """The User-Agent every request sends; analytics matches `dfo-study-client` to
    leave this traffic out."""
    return f"{CLIENT_NAME}/{CLIENT_VERSION} (adapter={host})"


@cache
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    """o200k_base tokens in `text`."""
    return len(_encoding().encode(text, disallowed_special=()))


def compact_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, default=str)


def refusal_code_from(
    *, meta: dict[str, Any] | None, structured: Any, text: str, is_error: bool
) -> str | None:
    """The DFO refusal code a result carries: `_meta` first, then the structured
    envelope, then the compact JSON line a refusal's text ends with. A result with
    `isError` and no code reads `error`; a success reads `None`."""
    refusal = (meta or {}).get(REFUSAL_META_KEY) or {}
    if code := refusal.get("code"):
        return str(code)
    if is_error and isinstance(structured, dict) and structured.get("code"):
        return str(structured["code"])
    if match := _TRAILING_ENVELOPE.search(text):
        try:
            envelope = json.loads(match.group(1))
        except json.JSONDecodeError:
            envelope = {}
        if code := envelope.get("code"):
            return str(code)
    return "error" if is_error else None


@dataclass
class CallRecord:
    """One MCP tool call as the model made it."""

    index: int
    tool: str
    arguments: dict[str, Any]
    result_text: str
    is_error: bool
    refusal_code: str | None
    latency_s: float | None
    meta: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return not self.is_error and self.refusal_code is None


@dataclass
class CaseTrace:
    """One host run end to end. `stop_reason` is `answered`, `call_cap`, `timeout`
    or `error`; `usage` is the model side as the adapter reports it."""

    case_id: str
    host: str
    arm: str
    model: str
    endpoint: str
    question: str
    calls: list[CallRecord] = field(default_factory=list)
    answer: str = ""
    stop_reason: str = "error"
    error: str | None = None
    wall_s: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)
    # Calls the host made that are no MCP tool, such as Claude's ToolSearch.
    host_calls: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Self:
        calls = [CallRecord(**c) for c in data.get("calls", [])]
        return cls(calls=calls, **{k: v for k, v in data.items() if k != "calls"})
