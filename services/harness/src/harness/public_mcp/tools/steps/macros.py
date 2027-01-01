"""The four `run_steps` macros, each a handler that runs analysis verbs in order.

A refusal of a call in the expansion becomes the macro's refusal: its message names the macro, and
`fix.verb` names the verb to call directly.

`share_of_total` divides by an explicit `whole_frame_ref`, else by the one member its side marks as
a whole total, else by the sum of the side's parties and residuals without group totals, as
`share_of` sums a side. Several marked wholes refuse `whole_ambiguous`. The digest's last sentence
says what the share divides by.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from analysis_mcp.runner.derived import DerivedUnread, read_graph_nodes
from common.materialisation.records.record_verdict import RecordVerdict, Verdict, frame_verdict
from common.mcp.refusal import RetryMode
from common.reading.breakdown_labels import label_cells
from common.reading.role_nouns import role_nouns
from mcp.types import ContentBlock, TextContent

from harness.cards.charts.rows import FrameRows, FrameUnread, read_frame
from harness.public_mcp.codes import PublicCode
from harness.public_mcp.ops.answers import (
    REFUSING_VERDICTS,
    frame_not_held,
    public_refusal,
    record_refusal,
    refused_op,
)
from harness.public_mcp.ops.executor import OpExecutor, OpHandler, OpResult
from harness.public_mcp.ops.refusals import DIRECT_VERBS
from harness.public_mcp.ops.roles import ROLE_WORDS
from harness.public_mcp.ops.stated import PickRefusal, facts_unavailable
from harness.public_mcp.tools.chart.words import FrameView
from harness.public_mcp.tools.steps.run import (
    FrameNotHeld,
    FrameState,
    StateOf,
    VersionFrame,
    made_by_step,
)
from harness.public_mcp.tools.steps.version_calls import side_column, version_calls

logger = logging.getLogger(__name__)


async def frame_state(frame: Mapping[str, str]) -> FrameState | None:
    """`None` for a frame an earlier step of the running plan made for which no version was read."""
    spec_id, content_version = frame["spec_id"], frame["content_version"]
    if spec_id.startswith("spec_") and content_version.startswith("cv_"):
        return await _spec_frame_state(spec_id, content_version, earlier_step=made_by_step(frame))
    if spec_id.startswith("ops_") and content_version.startswith("ocv_"):
        return VersionFrame()
    return FrameNotHeld()


async def _spec_frame_state(
    spec_id: str, content_version: str, *, earlier_step: bool
) -> FrameState | None:
    read = await frame_verdict(spec_id, content_version, logger=logger)
    if read.version is not None:
        return VersionFrame()
    if earlier_step:
        return None
    if read.verdict in REFUSING_VERDICTS and not read.needs_saved_reference:
        return read
    return VersionFrame() if read.needs_saved_reference else FrameNotHeld()


def macro_handlers(*, state_of: StateOf) -> dict[str, OpHandler]:
    def bound(macro: Any) -> OpHandler:
        op = macro.__name__

        async def handler(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
            try:
                return await macro(arguments, _Expansion(op, executor), state_of)
            except _RefusedError as refused:
                result = refused.result
            if result.child is None:
                return result
            converted = public_refusal(result, name=op)
            envelope = converted.refusal or {}
            # No call of the verb mends such a refusal, so none is named.
            if envelope.get("retry_mode") == RetryMode.DO_NOT_RETRY.value:
                return converted
            verb = DIRECT_VERBS[op]
            # The message states every value in `fix`, the added verb included.
            message = str(envelope.get("message", ""))
            if not re.search(rf"\b{verb}\b", message):
                message = f"{message} {op} calls {verb}.".lstrip()
            fix = {**envelope.get("fix", {}), "verb": verb}
            return replace(converted, refusal={**envelope, "message": message, "fix": fix})

        return handler

    return {
        macro.__name__: bound(macro) for macro in (top_n, change_over, total_by, share_of_total)
    }


def rank_handler(rank: OpHandler) -> OpHandler:
    """`rank` with each role word of `rank_by` sent as the frame column it names. A frame that
    cannot be described goes to the verb as given, which refuses it in its words.
    """

    async def handler(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
        words = arguments["rank_by"]
        if not any(word.strip().lower() in ROLE_WORDS for word in words):
            return await rank(arguments, executor)
        frame = dict(arguments["frame_ref"])
        described = await executor.call("describe_frame", {"frame_ref": frame})
        if not described.ok:
            return await rank(arguments, executor)
        view = FrameView.parse(frame, _view(described))
        columns: list[str] = []
        for word in words:
            column = side_column(word, view)
            if isinstance(column, PickRefusal):
                return refused_op(
                    "rank",
                    code=column.code,
                    retry_mode=RetryMode.CORRECT_AND_RETRY,
                    message=f"rank: {column.message}",
                    fix=column.fix,
                )
            columns.append(column)
        return await rank({**arguments, "rank_by": columns}, executor)

    return handler


class _RefusedError(Exception):
    """Stops a macro with `result`, its refusal."""

    def __init__(self, result: OpResult) -> None:
        self.result = result


@dataclass
class _Expansion:
    op: str
    executor: OpExecutor
    ran: list[str] = field(default_factory=list)

    async def run(self, tool: str, arguments: dict[str, Any]) -> OpResult:
        """`tool`'s result. Raises `_RefusedError` with its refusal, unconverted."""
        self.ran.append(tool)
        result = await self.executor.call(tool, arguments)
        if result.ok:
            return result
        raise _RefusedError(replace(result, expansion=tuple(self.ran)))

    def refuse(self, code: PublicCode, message: str, fix: dict[str, Any]) -> _RefusedError:
        result = refused_op(
            self.op,
            code=code,
            retry_mode=RetryMode.CORRECT_AND_RETRY,
            message=f"{self.op}: {message}",
            fix=fix,
        )
        return _RefusedError(replace(result, expansion=tuple(self.ran)))

    def done(self, result: OpResult, *, divisor: str | None = None) -> OpResult:
        """The last verb's result under the macro's name and expansion. `divisor` is the sentence
        saying what a share divides by.
        """
        content: Sequence[ContentBlock] = result.content
        if divisor is not None:
            text = "\n".join([result.text, divisor]) if result.text else divisor
            content = [TextContent(type="text", text=text)]
        return replace(result, op=self.op, content=content, expansion=tuple(self.ran))


def _refused(refusal: PickRefusal, exp: _Expansion) -> _RefusedError:
    return exp.refuse(refusal.code, refusal.message, refusal.fix)


def _frame_refusal(frame: Mapping[str, str], read: RecordVerdict, exp: _Expansion) -> _RefusedError:
    return _RefusedError(replace(record_refusal(exp.op, frame, read), expansion=tuple(exp.ran)))


async def _check_version(state_of: StateOf, frame: Mapping[str, str], exp: _Expansion) -> None:
    """Raise the refusal of a `frame` that is not of a dataset version."""
    state = await state_of(frame)
    if state is None:
        raise _refused(facts_unavailable(DIRECT_VERBS[exp.op]), exp)
    if isinstance(state, RecordVerdict):
        raise _frame_refusal(frame, state, exp)
    if isinstance(state, FrameNotHeld):
        raise _RefusedError(replace(frame_not_held(exp.op, frame), expansion=tuple(exp.ran)))


async def _expanded(args: Mapping[str, Any], exp: _Expansion, state_of: StateOf) -> OpResult:
    frame = args["frame_ref"]
    await _check_version(state_of, frame, exp)
    picked = version_calls(exp.op, args, await _frame_view(frame, exp))
    if isinstance(picked, PickRefusal):
        raise _refused(picked, exp)
    *firsts, last = picked
    for call in firsts:
        made = await exp.run(call.verb, {"frame_ref": dict(frame), **call.arguments})
        frame = made.frame_ref or frame
    return exp.done(await exp.run(last.verb, {"frame_ref": dict(frame), **last.arguments}))


async def _frame_view(frame: Mapping[str, str], exp: _Expansion) -> FrameView:
    return FrameView.parse(
        frame, _view(await exp.run("describe_frame", {"frame_ref": dict(frame)}))
    )


def _role_column(word: str, view: FrameView, exp: _Expansion) -> str:
    column = side_column(word, view)
    if isinstance(column, PickRefusal):
        raise _refused(column, exp)
    return column


async def top_n(args: Mapping[str, Any], exp: _Expansion, state_of: StateOf) -> OpResult:
    return await _expanded(args, exp, state_of)


async def change_over(args: Mapping[str, Any], exp: _Expansion, state_of: StateOf) -> OpResult:
    return await _expanded(args, exp, state_of)


async def total_by(args: Mapping[str, Any], exp: _Expansion, state_of: StateOf) -> OpResult:
    return await _expanded(args, exp, state_of)


async def share_of_total(args: Mapping[str, Any], exp: _Expansion, state_of: StateOf) -> OpResult:
    frame = dict(args["frame_ref"])
    await _check_version(state_of, frame, exp)
    part = args["part"]
    if not isinstance(part, Mapping) or len(part) != 1:
        raise exp.refuse(
            "part_invalid", "part names one party as {role: id}.", {"part": {"donor": "…"}}
        )
    ((role, member),) = part.items()
    view = await _frame_view(frame, exp)
    side = _role_column(args["over"], view, exp)
    if _role_column(role, view, exp) != side:
        raise exp.refuse(
            "part_outside_side",
            f"part's role {role!r} names another side than over={args['over']!r} ({side}).",
            {"over": side},
        )
    share = {"frame_ref": frame, "numerator_entity": {side: member}}
    whole = args.get("whole_frame_ref")
    if whole is not None:
        await _check_version(state_of, dict(whole), exp)
        result = await exp.run("share_of", {**share, "denominator_frame_ref": dict(whole)})
        return exp.done(result, divisor="The total is the frame passed as whole_frame_ref.")
    wholes = await _marked_wholes(view, frame, side, exp)
    if len(wholes) > 1:
        raise exp.refuse(
            "whole_ambiguous",
            f"The frame holds {len(wholes)} whole totals of {role_nouns(side)[1]}: "
            f"{', '.join(wholes)}. "
            "Filter the one that is the whole into its own step and pass it as "
            "whole_frame_ref.",
            {"wholes": wholes},
        )
    kept = await exp.run("filter", _keeping(frame, side, wholes)) if wholes else None
    if kept is not None and kept.frame_ref is not None:
        whole_frame = dict(kept.frame_ref)
        await _check_version(state_of, whole_frame, exp)
        result = await exp.run("share_of", {**share, "denominator_frame_ref": whole_frame})
        label = await _label(wholes[0], side)
        return exp.done(
            result, divisor=f"The total is {label}, the group total the source publishes."
        )
    result = await exp.run("share_of", share)
    noun = role_nouns(side)[0]
    return exp.done(
        result,
        divisor=f"The total is the sum of every {noun} in the data, leaving out group "
        "totals, so it can differ from the total the source publishes.",
    )


async def _label(value: str, column: str) -> str:
    labels = await label_cells(
        [(column, value)],
        read_nodes=read_graph_nodes,
        entity_columns=(column,),
        expected=(DerivedUnread,),
    )
    return labels.label(column, value) or value


async def _marked_wholes(
    view: FrameView, frame: Mapping[str, str], side: str, exp: _Expansion
) -> list[str]:
    """The whole totals `side` marks in the frame `view` describes. They are read from its rows,
    since a derived dataset's `filter` names members and not their kind.
    """
    whole = view.dimensions.get(f"{side}_party_whole")
    if whole is None or "true" not in whole.values:
        return []

    columns = (side, f"{side}_party_kind", f"{side}_party_whole")

    def marked(held: FrameRows) -> list[str]:
        rows = zip(*(held.frame.column(name).to_pylist() for name in columns), strict=True)
        return sorted({member for member, kind, cell in rows if (kind, cell) == ("total", "true")})

    wholes = await read_frame(frame, marked, required_columns=columns)
    if not isinstance(wholes, FrameUnread):
        return wholes
    if wholes.passes:
        busy = RecordVerdict(verdict=Verdict.RETRY, service="frame-store")
        raise _frame_refusal(frame, busy, exp)
    raise _RefusedError(
        replace(
            frame_not_held(exp.op, frame),
            expansion=tuple(exp.ran),
            upstream_code=wholes.upstream_code,
        )
    )


def _keeping(frame: Mapping[str, str], side: str, members: Sequence[str]) -> dict[str, Any]:
    predicate = {"kind": "category_match", "column": side, "values": list(members)}
    return {"frame_ref": dict(frame), "predicates": [predicate]}


def _view(result: OpResult) -> dict[str, Any]:
    view = result.structured_content
    return dict(view) if isinstance(view, Mapping) else {}
