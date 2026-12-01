"""The operations a `run_steps` plan runs, and the executor each one runs through.

A step names an op of the S2 catalogue (`harness.mcp_v2.catalogue.OPS`) and its
arguments, with every frame argument already resolved to the `{spec_id,
content_version}` pair a result returned. An `OpHandler` runs one op. An analysis
verb's handler sends one call to the child tool of the same name; a macro's sends
several, and a chart's sends presentation-mcp's. Every handler reaches a child only
through the `OpExecutor` it is handed, which runs one child tool in process and
answers with an `OpResult`. An executor never raises for a refusal: a child's refusal,
and arguments the child rejects, come back as an `OpResult` whose `refusal` is set.

`OpResult.expansion` names the child tools an op ran, in order, so a macro's result
says which verbs it split into: `("rank",)` for `rank`, and for a macro the verb of
each call it sent.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from mcp.types import ContentBlock, TextContent


@dataclass(frozen=True, kw_only=True)
class OpResult:
    """What one op answered.

    Attributes:
        op: The op the step named.
        content: The content blocks the op answered with; the first text block is its
            digest, or a refusal's text.
        refusal: The refusal envelope, `{code, retry_mode, message, fix, ...}`, when the
            op refused, else `None`.
        frame_ref: The `{spec_id, content_version}` pair of the frame the op produced,
            `None` for an op that produced none or refused.
        meta: The `_meta` the child's result carried, such as its frame's moves.
        expansion: The child tools the op ran, in the order it ran them.
    """

    op: str
    content: Sequence[ContentBlock]
    refusal: Mapping[str, Any] | None = None
    frame_ref: Mapping[str, str] | None = None
    meta: Mapping[str, Any] | None = None
    expansion: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.refusal is None

    @property
    def code(self) -> str | None:
        """The refusal's code, `None` when the op ran."""
        return None if self.refusal is None else self.refusal.get("code")

    @property
    def text(self) -> str:
        """Every text block of `content`, joined by newlines."""
        return "\n".join(block.text for block in self.content if isinstance(block, TextContent))


class OpExecutor(Protocol):
    """Runs one child tool in process, inside the `run_steps` call that admitted the
    plan, so nothing it runs is charged against the public limits a second time."""

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        """Run the child tool `tool` with `arguments` as a public caller would send
        them. The result's `op` is `tool` and its `expansion` is `(tool,)`.

        A refusal, and arguments the tool rejects, answer as an `OpResult` with
        `refusal` set; nothing a child refuses is raised.
        """
        ...


# Runs one op of a step: its arguments, frame arguments resolved to pairs, and the
# executor its child calls go through.
type OpHandler = Callable[[Mapping[str, Any], OpExecutor], Awaitable[OpResult]]
