"""The operations a `run_steps` plan runs, and the executor each one runs through.

A step names an op of the catalogue (`harness.public_mcp.catalogue.OPS`) and its
arguments, with every frame argument already resolved to the `{spec_id,
content_version}` pair a result returned. An `OpHandler` runs one op. An analysis
verb's handler sends one call to the child tool of the same name; a macro's sends
several, and a chart's sends presentation-mcp's. Every handler reaches a child only
through the `OpExecutor` it is handed, which runs one child tool in process and
answers with an `OpResult`. An executor never raises for a refusal: a child's refusal,
and arguments the child rejects, come back as an `OpResult` whose `child` is the
refusal narrowed to a `harness.public_mcp.ops.refusals.ChildRefusal`, which holds no text
a caller is shown.

A public tool or op answers a child's refusal with one it builds from that value
(`public_refusal`), in `/mcp`'s terms (`harness.public_mcp.ops.refusals`). The tool's
boundary (`as_tool_result`) converts a refusal no handler converted, names the tool and
its arguments in `fix` (`harness.public_mcp.ops.refusals.stamped`), and renders the one
text block, the envelope and the `_meta` a caller reads.

`OpResult.expansion` names the child tools an op ran, in order, so a macro's result
says which verbs it split into: `("rank",)` for `rank`, and for a macro the verb of
each call it sent.

`ChildExecutor` is the executor `run_steps` hands its handlers. It calls the child
server that serves a tool directly, through that child's own middleware, as `mount()`
does, so the public parent's admission, call limit and `Next:` line do not run again
for an op. Under the public profile (`Profile`) it applies the public call helpers of
`harness.public_mcp.server.middleware` as a public call does: `public_arguments` writes each forced
argument over what the step sent, and `register_bare_specs` registers a `spec_` id
passed alone. The op runs under the `run_steps` call's own deadline
(`common.service.call_limit.current_call_deadline`), which the context it runs in carries.

Studio calls the same children in process through a vouched executor's `raw_call`
(`harness.pipeline.surface.parent.call_child`, for
`harness.pipeline.surface.parent.ParentSurface` and for `McpResolver` and `McpExecutor` in
`harness.studio.clients`), which sends its
arguments as the child takes them and answers with the child's whole result.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, Protocol

from analysis_mcp.summary.result import IMPLEMENTATION_VERSIONS
from common.apis.derived_replay import DEFAULT_RETRY_AFTER_S
from common.apis.move_facts import MoveFacts
from common.materialisation.records.record_verdict import RecordVerdict, Verdict
from common.mcp.refusal import REFUSAL_META_KEY, RetryMode, log_unexpected_error, refusal_meta
from common.mcp.refusal_result import refusal_result
from common.moves.rules import frame_moves
from common.service.supplied_call import ProgressSink, supplying_call
from common.telemetry.uri_redaction import redact_uris
from fastmcp import FastMCP
from fastmcp.exceptions import DisabledError, FastMCPError, NotFoundError, ValidationError
from fastmcp.server.telemetry import seam_span
from fastmcp.tools.base import ToolResult
from mcp.types import ContentBlock, TextContent
from pydantic import ValidationError as SchemaValidationError

from harness.public_mcp.ops.refusals import (
    PUBLIC_REFUSALS,
    ChildRefusal,
    narrowed,
    public_envelope,
    stamped,
)
from harness.public_mcp.server.middleware import public_arguments, register_bare_specs

logger = logging.getLogger(__name__)

# The child tool that writes a component: a create, or a patch of the one it names.
_WRITE_TOOL = "write_component"
# What a write an op sends does: makes a new component, or patches the one it names.
type WriteKind = Literal["create", "patch"]
type WriteSink = Callable[[WriteKind, str | None], None]
_WRITE_SINK: ContextVar[WriteSink | None] = ContextVar("write_sink", default=None)


def note_write(kind: WriteKind, *, component_id: str | None = None) -> None:
    """Tell the step running this op that it is sending a write of `kind`, a patch
    naming `component_id`, as the write goes to the child (`ChildExecutor.call`), so a
    step cut or refused after it knows its write may have landed (`recording_writes`)."""
    if (sink := _WRITE_SINK.get()) is not None:
        sink(kind, component_id)


@contextmanager
def recording_writes(sink: WriteSink) -> Generator[None]:
    """Pass each write an op notes (`note_write`) within the block to `sink`."""
    token = _WRITE_SINK.set(sink)
    try:
        yield
    finally:
        _WRITE_SINK.reset(token)


@dataclass(frozen=True)
class OpWarning:
    """A caveat an op's result states: its `code`, and the sentence saying what it
    covers, `None` where the result states the code alone."""

    code: str
    detail: str | None = None


@dataclass(frozen=True, kw_only=True)
class OpResult:
    """What one op answered.

    Attributes:
        op: The op the step named.
        content: The content blocks a success answered with, the first text block its
            digest. A refusal has none: its text is rendered at the boundary.
        refusal: The public refusal envelope, `{code, retry_mode, message, fix, ...}`,
            when the op refused and the refusal is the public tool's own or converted
            (`public_refusal`), else `None`.
        child: A child's refusal not yet converted, else `None`.
        upstream_code: The upstream service's own code a converted child refusal
            names, which the boundary states in `_meta` alone.
        frame_ref: The `{spec_id, content_version}` pair of the frame the op produced,
            `None` for an op that produced none or refused.
        meta: The `_meta` a success carried, such as its frame's moves.
        structured_content: The `structuredContent` a success carried, such as an MCP
            App view's layout.
        expansion: The child tools the op ran, in the order it ran them.
        warnings: The caveats a success states: an analysis verb's structured
            `warnings` (`op_result`), and a chart's caveats on the card it wrote
            (`harness.public_mcp.tools.chart.run.card_warnings`).
        component: The `{component_id, write_token}` handle of the component a chart
            wrote or left as it was, `None` for any other op.
    """

    op: str
    content: Sequence[ContentBlock]
    refusal: Mapping[str, Any] | None = None
    child: ChildRefusal | None = None
    upstream_code: str | None = None
    frame_ref: Mapping[str, str] | None = None
    meta: Mapping[str, Any] | None = None
    structured_content: Mapping[str, Any] | None = None
    expansion: tuple[str, ...] = ()
    warnings: tuple[OpWarning, ...] = ()
    component: Mapping[str, str] | None = None

    @property
    def ok(self) -> bool:
        return self.refusal is None and self.child is None

    @property
    def code(self) -> str | None:
        """The refusal's code, `None` when the op ran."""
        if self.child is not None:
            return self.child.code
        return None if self.refusal is None else self.refusal.get("code")

    @property
    def facts(self) -> MoveFacts | None:
        """The move facts dfo-apis states over `frame_ref`, as the child's result carries
        them beside its moves (`common.moves.rules.FrameMoves.facts`); `None` when it
        carries none, or carries them in a shape outside the contract."""
        try:
            carried = frame_moves(self.meta)
        except SchemaValidationError:
            return None
        return None if carried is None else carried.facts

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
        `child` set; nothing a child refuses is raised.
        """
        ...


# Runs one op of a step: its arguments, frame arguments resolved to pairs, and the
# executor its child calls go through.
type OpHandler = Callable[[Mapping[str, Any], OpExecutor], Awaitable[OpResult]]


class Profile(StrEnum):
    """Which arguments a `ChildExecutor` sends a child, chosen when it is built and
    never by a request.

    `PUBLIC` is an outside caller's: `public_arguments` refuses an argument the
    public form hides and writes each forced one over what was sent, and a bare
    `spec_` id is registered before the call (`register_bare_specs`). `VOUCHED` is
    Studio's: arguments pass as sent, as the child takes them, so
    `rolling` and `anchor_key` reach `growth`, `rank` and `filter`,
    `rebuild_lost_frames` and `rolling_follows_tree` stay as Studio set them, and
    `place_types` is Studio's. A vouched call registers nothing. `/mcp` builds a public executor
    only (`harness.public_mcp.server.combined`).
    """

    PUBLIC = "public"
    VOUCHED = "vouched"


class ChildExecutor:
    """Runs a child tool in process on the first of `servers` that serves it.

    `call` answers as an `OpExecutor`: a tool no server serves refuses
    `capability_unavailable`, since presentation-mcp mounts no tools when it starts
    degraded; arguments the tool's schema refuses `request_invalid`, naming the
    first argument refused; and any other failure `internal_error`. `raw_call`
    answers with the child's whole `ToolResult`, as an MCP client reads it.

    Args:
        servers: The child servers a public parent mounts, such as analysis-mcp's.
        profile: The arguments each call sends (`Profile`).
    """

    def __init__(self, *, servers: Sequence[FastMCP], profile: Profile = Profile.PUBLIC) -> None:
        self._servers = tuple(servers)
        self._profile = Profile(profile)
        self._by_tool: dict[str, FastMCP] = {}

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        server = await self._server_of(tool)
        if server is None:
            return _refused_child(tool, "capability_unavailable", RetryMode.DO_NOT_RETRY)
        try:
            result = await self._send(server, tool, arguments)
        except ValidationError as exc:
            return _refused_child(
                tool, "request_invalid", RetryMode.CORRECT_AND_RETRY, argument=_argument_of(exc)
            )
        except Exception:
            log_unexpected_error(logger, f"run_steps: op {tool}")
            return _refused_child(tool, "internal_error", RetryMode.DO_NOT_RETRY)
        return op_result(tool, result)

    async def raw_call(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        *,
        meta: Mapping[str, Any] | None = None,
        on_progress: ProgressSink | None = None,
    ) -> ToolResult:
        """Run the child tool `tool` with `arguments` as the harness's own call, and
        answer as the child answers an MCP client.

        The call is marked as the harness's (`common.service.supplied_call`), so it runs
        under the vouched profile alone. `meta` is the call's `_meta` and
        `on_progress` hears its progress. It runs inside a SERVER span of its own,
        opened as fastmcp's HTTP seam opens one (`fastmcp.server.telemetry.
        seam_span`), so the child's middleware writes its input and output on the
        call's span and leaves the caller's alone.

        A refusal is the child's whole result, text, blocks and `_meta` included. A
        name no server claims is sent to the one server an executor holds, whose
        middleware answers it as it answers over the wire, such as analysis-mcp
        naming its verbs. An error fastmcp returns to a client as a result, such as
        arguments the schema refuses or a name an executor of several servers
        cannot place, answers as fastmcp answers it on the wire: `is_error` set and
        the error's text as the one block. Any other exception is raised, as the
        wire raises it to the client.

        Raises:
            ValueError: This executor runs under the public profile.
        """
        if self._profile != Profile.VOUCHED:
            raise ValueError("raw_call is the harness's own call; build a vouched executor")
        server = await self._server_of(tool)
        if server is None and len(self._servers) == 1:
            server = self._servers[0]
        if server is None:
            return _wire_error(f"Unknown tool: {tool!r}")
        try:
            with (
                supplying_call(meta=meta, on_progress=on_progress),
                seam_span("tools/call", server.name),
            ):
                return await self._send(server, tool, arguments)
        except (DisabledError, NotFoundError):
            return _wire_error(f"Unknown tool: {tool!r}")
        except FastMCPError as exc:
            return _wire_error(str(exc))

    async def _send(self, server: FastMCP, tool: str, arguments: Mapping[str, Any]) -> ToolResult:
        """Call `tool` on `server` with `arguments` as this executor's profile sends
        them, raising what the call raises."""
        if self._profile == Profile.VOUCHED:
            sent = dict(arguments)
            refused = None
        else:
            sent = public_arguments(tool, arguments)
            refused = await register_bare_specs(tool, sent)
        if refused is None and tool == _WRITE_TOOL:
            # Noted as the write goes to the child, after every check of the
            # executor's own, so a step cut before this point sent nothing.
            component_id = sent.get("component_id")
            note_write(
                "create" if component_id is None else "patch",
                component_id=None if component_id is None else str(component_id),
            )
        return refused or await server.call_tool(tool, sent)

    async def _server_of(self, tool: str) -> FastMCP | None:
        if tool not in self._by_tool:
            for server in self._servers:
                if await server.get_tool(tool) is not None:
                    self._by_tool[tool] = server
                    break
        return self._by_tool.get(tool)


def _wire_error(text: str) -> ToolResult:
    """The error result fastmcp sends a client for a call it could not run: `text` as
    the one block and no structured content."""
    return ToolResult(content=[TextContent(type="text", text=text)], is_error=True)


def _refused_child(
    tool: str, code: str, retry_mode: RetryMode, *, argument: str | None = None
) -> OpResult:
    """The executor's own refusal of a call to `tool`, as a child's."""
    child = ChildRefusal(
        tool=tool,
        code=code,
        retry_mode=retry_mode,
        retry_after_s=None,
        upstream_code=None,
        data={},
        argument=argument,
    )
    return OpResult(op=tool, content=[], child=child, expansion=(tool,))


def _argument_of(exc: ValidationError) -> str | None:
    """The argument the first error the schema raised names, from the pydantic errors
    `exc` was raised from."""
    cause = exc.__cause__
    if not isinstance(cause, SchemaValidationError):
        return None
    for error in cause.errors():
        if error["loc"]:
            return str(error["loc"][0])
    return None


def op_result(op: str, result: ToolResult) -> OpResult:
    """`result`, a child tool's answer to the call `op` sent, as an `OpResult` whose
    `expansion` is `(op,)`. A success's frame is the pair an analysis verb's
    `structuredContent` names (`_frame_of`). A refusal is narrowed to a `ChildRefusal`
    from its envelope (`_child_envelope`) and the `upstream_code` its `_meta` states; the
    rest of it, text, blocks and `_meta`, is dropped here."""
    if result.is_error:
        stated = (result.meta or {}).get(REFUSAL_META_KEY) or {}
        envelope = _child_envelope(result)
        upstream_code = stated.get("upstream_code", envelope.get("upstream_code"))
        child = narrowed(
            op,
            envelope,
            upstream_code=upstream_code,
            limit_name=stated.get("limit_name"),
            detail=stated.get("detail"),
        )
        return OpResult(op=op, content=[], child=child, expansion=(op,))
    return OpResult(
        op=op,
        content=result.content,
        frame_ref=_frame_of(op, result),
        meta=result.meta,
        structured_content=result.structured_content,
        expansion=(op,),
        warnings=_stated_warnings(result.structured_content),
    )


def _stated_warnings(structured: Mapping[str, Any] | None) -> tuple[OpWarning, ...]:
    """The codes of the `warnings` a child's `structuredContent` states, as an analysis
    verb's answer states them."""
    stated = (structured or {}).get("warnings")
    if not isinstance(stated, list):
        return ()
    return tuple(
        OpWarning(code=str(warning["code"]))
        for warning in stated
        if isinstance(warning, Mapping) and "code" in warning
    )


def _child_envelope(result: ToolResult) -> dict[str, Any]:
    """The refusal envelope of `result`, a child's refusal: its `structuredContent`
    when that is the envelope, else the envelope line its refusal text ends with
    (`common.mcp.refusal.refusal_text`). presentation-mcp answers a client that draws views,
    or may, with a notice view in `structuredContent` and the envelope in the text
    alone. The code is the one `_meta` carries under `REFUSAL_META_KEY`, which every
    child's refusal states."""
    structured = result.structured_content
    if isinstance(structured, dict) and "code" in structured and "retry_mode" in structured:
        envelope = dict(structured)
    else:
        envelope = _text_envelope(result.content) or {}
    stated = (result.meta or {}).get(REFUSAL_META_KEY) or {}
    if stated.get("code"):
        envelope["code"] = stated["code"]
    envelope.setdefault("code", "internal_error")
    return envelope


def _text_envelope(content: Sequence[ContentBlock]) -> dict[str, Any] | None:
    """The envelope line the last refusal text in `content` ends with, `None` when no
    block ends with one."""
    for block in reversed(content):
        if isinstance(block, TextContent) and (line := _envelope_line(block.text)) is not None:
            return line
    return None


def _envelope_line(text: str) -> dict[str, Any] | None:
    """The refusal envelope `text`'s last paragraph holds, `None` when it holds none."""
    try:
        line = json.loads(text.rpartition("\n\n")[2])
    except ValueError:
        return None
    return line if isinstance(line, dict) and "code" in line else None


def public_refusal(
    result: OpResult,
    *,
    name: str,
    argument: str | None = None,
    sent: Mapping[str, str] | None = None,
) -> OpResult:
    """`result` as the public tool or op `name` answers it: a success, or a refusal
    already converted, unchanged, and a child's refusal as `name`'s own
    (`harness.public_mcp.ops.refusals.public_envelope`), with `argument`, the caller's
    argument it concerns, when given, and `sent`, the keys of the payload `name` sent the
    child that the caller's arguments set, with the argument that set each, when known. A code whose row the public tool's validation was
    meant to refuse first (`Row.prevalidated`) is logged as a public seam gap, with the
    argument and the diagnostics (`ChildRefusal.diagnostics`) the child states."""
    child = result.child
    if child is None:
        return result
    row = PUBLIC_REFUSALS.get((child.tool, child.code))
    if row is not None and row.prevalidated:
        logger.warning(
            "public seam gap tool=%s code=%s caller=%s%s",
            child.tool,
            child.code,
            name,
            _gap_details(child),
        )
    return dataclasses.replace(
        result,
        op=name,
        content=[],
        refusal=public_envelope(child, name=name, argument=argument, sent=sent),
        child=None,
        upstream_code=child.upstream_code,
        meta=None,
        structured_content=None,
    )


# The most characters of each value a seam gap's log line carries, quoted. A platform's
# structural-validation detail quotes the value it refused, then says what was wrong
# with it, so a cut value keeps its head and its tail.
_LOGGED_CHARS = 4_000


def _gap_details(child: ChildRefusal) -> str:
    """The argument and diagnostics `child` states, as the tail of a seam gap's log line,
    each with the credentials in its URIs cut out (`common.telemetry.uri_redaction.redact_uris`),
    then quoted and cut to `_LOGGED_CHARS` (`_clipped`); empty when it states none."""
    stated = {"argument": child.argument, **child.diagnostics}
    return "".join(
        f" {key}={_clipped(repr(redact_uris(value)))}"
        for key, value in stated.items()
        if value is not None
    )


def _clipped(text: str, *, limit: int = _LOGGED_CHARS) -> str:
    """`text` within `limit` characters: whole when it fits, else its head and its tail
    around a marker counting the characters cut, or its head alone when `limit` leaves no
    room beside the marker."""
    if len(text) <= limit:
        return text
    if limit <= len(f"...[{len(text)} chars cut]..."):
        return text[:limit]
    cut = len(text) - limit
    while True:
        marker = f"...[{cut} chars cut]..."
        kept = limit - len(marker)
        if len(text) - kept == cut:
            break
        cut = len(text) - kept
    head = (kept + 1) // 2
    return f"{text[:head]}{marker}{text[len(text) - (kept - head) :]}"


def refused_op(
    op: str, *, code: str, retry_mode: RetryMode, message: str, fix: dict[str, Any]
) -> OpResult:
    """An `OpResult` refusing `op` with `code`: the public tool's or op's own refusal,
    before or between its child calls. Its `expansion` is `(op,)`, as a child's
    refusal's is."""
    refusal = {"code": code, "retry_mode": retry_mode.value, "message": message, "fix": fix}
    return OpResult(op=op, content=[], refusal=refusal, expansion=(op,))


# The verdicts of a `spec_` frame's record read that refuse before any call
# (`record_refusal`); every other verdict lets the call go on.
REFUSING_VERDICTS = frozenset(
    {Verdict.UNKNOWN_RENDERING, Verdict.RETRY, Verdict.GONE, Verdict.REVOKED}
)


def record_refusal(op: str, frame: Mapping[str, str], read: RecordVerdict) -> OpResult:
    """`op`'s refusal over the `spec_` frame `frame` whose mint record read gave `read`,
    a verdict that refuses before any call (`REFUSING_VERDICTS`), with
    the code and retry mode analysis-mcp's verbs give it: `service_unavailable` after a
    delay, `rendering_not_recorded` with the record's `options`, `frame_expired` or
    `snapshot_revoked`, the last three with `next_step` naming `get_data`, a key
    `refusals.stamped` keeps. The macros and `chart` both refuse with it.

    Raises:
        ValueError: For a verdict that does not refuse.
    """
    pair = {"spec_id": frame["spec_id"], "content_version": frame["content_version"]}
    named = f"{pair['spec_id']}, {pair['content_version']}"
    fetch_again = "Call get_data for the same data and pass the new frame_ref it returns."
    fix: dict[str, Any] = {**pair, "next_step": "get_data"}
    match read.verdict:
        case Verdict.UNKNOWN_RENDERING:
            code, message = (
                "rendering_not_recorded",
                f"The frame {named} was fetched with {', '.join(read.options)}, which this "
                "call cannot read the frame with.",
            )
            fetch_again = (
                "Call get_data for the same data without those options and pass the new "
                "frame_ref it returns."
            )
            fix = {**pair, "options": list(read.options), "next_step": "get_data"}
        case Verdict.GONE:
            code, message = (
                "frame_expired",
                f"The file the frame {named} was read from aged out or was replaced.",
            )
        case Verdict.REVOKED:
            code, message = "snapshot_revoked", f"The data behind the frame {named} was taken down."
        case Verdict.RETRY:
            result = refused_op(
                op,
                code="service_unavailable",
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
                message=(
                    f"{op}: The record of the frame {named} could not be read just now. "
                    f"Retry the same call after {DEFAULT_RETRY_AFTER_S:.1f}s."
                ),
                fix={**pair, "service": read.service},
            )
            refusal = {**(result.refusal or {}), "retry_after_s": DEFAULT_RETRY_AFTER_S}
            return dataclasses.replace(result, refusal=refusal)
        case _:
            raise ValueError(f"the verdict {read.verdict} refuses nothing")
    return refused_op(
        op,
        code=code,
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message=f"{op}: {message} {fetch_again}",
        fix=fix,
    )


def as_tool_result(result: OpResult, *, tool: str, accepted: Sequence[str]) -> ToolResult:
    """`result` as the public tool `tool`, taking `accepted`, answers: a success's
    content, structured content and `_meta`; a refusal converted (`public_refusal`),
    stamped with `tool` and `accepted` (`harness.public_mcp.ops.refusals.stamped`), and
    rendered as one text block and its envelope, with `_meta` stating the code and the
    upstream service's own code alone."""
    if result.ok:
        structured = result.structured_content
        return ToolResult(
            content=list(result.content),
            structured_content=dict(structured) if structured is not None else None,
            meta=dict(result.meta) if result.meta is not None else None,
        )
    converted = public_refusal(result, name=tool)
    envelope = stamped(converted.refusal or {}, kind="tool", name=tool, accepted=accepted)
    rendered = refusal_result(
        code=envelope["code"],
        retry_mode=RetryMode(envelope["retry_mode"]),
        message=envelope["message"],
        fix=envelope["fix"],
        retry_after_s=envelope.get("retry_after_s"),
    )
    return ToolResult(
        content=rendered.content,
        structured_content=rendered.structured_content,
        meta=refusal_meta(code=envelope["code"], upstream_code=converted.upstream_code),
        is_error=True,
    )


def verb_handler(verb: str) -> OpHandler:
    """The handler of an analysis verb: one call to the child tool of its name. A
    refusal is converted where the step is answered
    (`harness.public_mcp.tools.steps.run.render_plan`)."""

    async def handler(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        return await executor.call(verb, arguments)

    return handler


def _frame_of(op: str, result: ToolResult) -> Mapping[str, str] | None:
    """The frame an analysis verb produced: the `{spec_id, content_version}` pair its
    `structuredContent` (`analysis_mcp.summary.result.VerbResult`) names. `None` for every other
    tool, whose result produces no frame. The moves `_meta` only feeds the `Next:` line,
    so a result without it still names its frame."""
    if op not in IMPLEMENTATION_VERSIONS:
        return None
    structured = result.structured_content or {}
    spec_id, content_version = structured.get("spec_id"), structured.get("content_version")
    if isinstance(spec_id, str) and isinstance(content_version, str):
        return {"spec_id": spec_id, "content_version": content_version}
    return None


def vouched_executor(server: FastMCP) -> ChildExecutor:
    """A `ChildExecutor` over `server` alone under `Profile.VOUCHED`: the harness's
    own calls in process (`harness.pipeline.surface.parent.ParentSurface` and
    `McpResolver` and `McpExecutor` in `harness.studio.clients`)."""
    return ChildExecutor(servers=[server], profile=Profile.VOUCHED)
