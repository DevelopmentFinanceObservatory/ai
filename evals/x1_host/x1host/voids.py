"""Which runs are void: those a transport error or an infrastructure 5xx ended or
broke, from the MCP endpoint or the model provider, including the provider's 429.

Everything else is the run's outcome, whatever it cost the arm: a DFO refusal such
as `service_unavailable` from mint admission, a call past its bound, a model that
never answered, a host that timed out.
"""

from __future__ import annotations

import re

from x1host.trace import CaseTrace

_TRANSPORT = re.compile(
    r"\b(?:ConnectError|ConnectTimeout|ReadTimeout|ReadError|WriteError|WriteTimeout|"
    r"RemoteProtocolError|ServerDisconnectedError|ClientConnectorError|"
    r"ConnectionResetError|ConnectionRefusedError|BrokenResourceError|ClosedResourceError)\b"
)
# An HTTP status the endpoint or provider answered with: a 5xx, or the provider's 429,
# followed by its reason phrase or a closing quote, or after "status" or "status code".
_STATUS = re.compile(
    r"(?<!\d)(?P<a>5\d\d|429)(?!\d)(?:\s+[A-Z_]{4,}|\s+[A-Z][a-z]+|')"
    r"|[Ss]tatus(?: code)?:? (?P<b>5\d\d|429)\b"
)


def _infrastructure(text: str) -> str | None:
    if found := _TRANSPORT.search(text):
        return found.group(0)
    if found := _STATUS.search(text):
        return f"status {found['a'] or found['b']}"
    return None


def void_reason(trace: CaseTrace) -> str | None:
    """Why `trace` is void, or `None` when it counts as the arm's outcome."""
    if trace.stop_reason == "error" and trace.error and (reason := _infrastructure(trace.error)):
        return f"run: {reason}"
    for call in trace.calls:
        if call.refusal_code == "mcp_error" and (reason := _infrastructure(call.result_text)):
            return f"{call.tool}: {reason}"
    return None
