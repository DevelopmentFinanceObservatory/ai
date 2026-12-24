"""The four `run_steps` macros, each a handler that runs analysis verbs in order.

A macro is a named way to select one call the engine stated over its frame and that
runs. It reads the move facts dfo-apis states over the frame
(`common.apis.move_facts.MoveFacts`) through a `FactsOf` such as `stated_facts`, which takes
an earlier step's facts from its result and any other frame's from dfo-apis, lists the
calls they state (`harness.public_mcp.ops.stated.menu`) and selects one with the model's words
(`harness.public_mcp.ops.stated.choose`). `top_n`, `change_over` and `total_by` are each a pure
expansion (`expand`), which returns the whole call or the refusal, and a runner, which
sends that call or raises the refusal before any call. A pair dfo-apis holds no frame
under refuses `frame_not_held` (`harness.public_mcp.ops.answers.frame_not_held`). Facts
that cannot be read refuse `facts_unavailable`, naming the verb to call directly. Over a
frame of a `/v2` dataset version, which states none, the call is written from the frame's
own dimensions (`harness.public_mcp.tools.steps.version_calls`) and dfo-apis judges it. A `spec_` frame whose
mint record read refuses (`common.materialisation.records.record_verdict.Verdict`) refuses as every
reader of the frame does (`_frame_refusal`): `service_unavailable` after a delay for a
read that failed, `rendering_not_recorded` for a frame fetched with options no read
carries, mended by `get_data` without the options in `fix.options`, `frame_expired` for a frame whose file dfo-apis no longer serves and
`snapshot_revoked` for one read from a version it took down, both mended by `get_data`.
Only `share_of_total` runs tools first, to find the frame that divides.

- `top_n` runs the stated `rank` over its `by` side, with `limit` set to `n`. A window
  the model names narrows the stated one, and `place_level` keeps one level of place.
- `change_over` runs the stated `growth` over its `by` side, or the first stated growth
  when no side is named, of the model's `change` when named. A window the model names
  narrows the stated one. A root of several StatVars is read summed by dfo-apis before
  the growth (its summed read), so the macro sends no sum of its own.
- `total_by` runs the `aggregate` sum the facts state runs, grouped by at most one side
  and the period, with `place_level` when named. `time_period` among its `by` words
  names the period, which every sum already groups by.
- `share_of_total` runs one `share_of` of the part over its side's whole, one share per
  period, which sums each side across every role as `sum_all` states. The part is
  pooled over `frame_ref`, so that frame's facts state whether its sum runs. An
  explicit `whole_frame_ref` is the whole, and its own facts state whether its sum
  runs too. Otherwise the macro reads the frame's dimensions (`describe_frame`): when
  its side marks a whole total (`{side}_party_kind` `total` and `{side}_party_whole`
  `true`), a `filter` keeps those rows, by member over a frame of a `/v2` dataset version,
  whose marks are read from its rows; one whole total is the denominator frame,
  whose facts are read beside the part's, and several refuse `whole_ambiguous`,
  listing them. With none, the whole is the sum of the side's parties and residuals,
  group totals left out, as `share_of` sums a side, and the frame's own facts are
  read. The digest's last sentence says what the share divides by.

Each result's `expansion` names the tools the macro ran, in order. A refusal of a call
in the expansion is the macro's own (`harness.public_mcp.ops.answers.public_refusal`): the
code and retry mode its row sends for the called tool's code, the data that row names, a
message naming the macro, and `fix.verb`, the verb to call directly for the call the macro
states (`share_of` for `share_of_total`). A refusal sent `do_not_retry` names no verb,
since no corrected call mends it. The macro's own refusals, before any call, name that
verb the same way where the facts leave the choice to it (`harness.public_mcp.ops.stated`).
Its `expansion` keeps every tool run up to and including the one that refused.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from http import HTTPStatus
from typing import Any

from analysis_mcp.runner.derived import DerivedUnread, read_graph_nodes
from common.apis.move_facts import MoveFacts
from common.materialisation.records.record_verdict import RecordVerdict, Verdict, frame_verdict
from common.mcp.refusal import RetryMode
from common.reading.breakdown_labels import label_cells
from common.reading.role_nouns import role_nouns
from common.service.call_limit import current_call_deadline
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.errors import UpstreamError
from mcp.types import ContentBlock, TextContent
from pydantic import ValidationError

from harness.cards.charts.rows import FrameRows, FrameUnread, read_frame
from harness.public_mcp.catalogue import TopN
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
from harness.public_mcp.ops.stated import (
    PickedCall,
    PickRefusal,
    Verb,
    choose,
    facts_unavailable,
    menu,
    resolve,
)
from harness.public_mcp.tools.chart.words import FrameView
from harness.public_mcp.tools.steps.run import (
    FactsOf,
    FrameNotHeld,
    StatedFacts,
    VersionFrame,
    step_facts,
)
from harness.public_mcp.tools.steps.version_calls import side_column, version_calls

logger = logging.getLogger(__name__)

# dfo-apis' snapshot of one dataset version, which states the move facts of each file
# it lists and, when they agree, of the version.
SNAPSHOT_ROUTE = "/api/datasets/{id}/{content_version}"
# dfo-apis' manifest of one derived frame, which states the move facts the analysis
# answer that computed it stated, `null` when none did.
DERIVED_ROUTE = "/api/datasets/derived/{ops_id}/{ocv}"


async def stated_facts(
    frame: Mapping[str, str],
) -> StatedFacts | None:
    """The move facts over the frame `frame` names, from one source per kind of frame:

    - a frame an earlier step of the plan produced: the facts that step's result
      carried (`harness.public_mcp.tools.steps.run.step_facts`), `None` when it carried none, with no
      call to dfo-apis' version 1 routes;
    - an `ops_` frame: the `move_facts` of its derived manifest (`DERIVED_ROUTE`), which
      the newest stored analysis answer naming the pair stated;
    - a `spec_` frame: the `move_facts` of the snapshot `artifacts[]` entry
      (`SNAPSHOT_ROUTE`) whose `artifact_digest` is the one its mint record names
      (`common.materialisation.records.record_verdict.frame_verdict`), read at the dataset version the
      record names. A frame `get_data` fetched is held under a pair dfo-apis never
      stored, so its record names the version and the file. A pair neither the store
      nor dfo-apis names (`Verdict.SEND_AS_GIVEN`) states no facts, and is read as given,
      as every verb sends it (`analysis_mcp.runner.tree.root_node`).

    `VersionFrame` for a frame of a `/v2` dataset version, held in the store or served by
    dfo-apis (`RecordVerdict.version`), one an earlier step produced included.

    `FrameNotHeld` when dfo-apis answers 404 for the pair a verb would send it: an `ops_`
    frame's derived manifest, or a pair nothing names read as given. A verb over that
    pair refuses `frame_not_held` the same way. The verdict of a `spec_` frame's record
    read when it refuses (`harness.public_mcp.ops.answers.REFUSING_VERDICTS`): a record
    naming an option no read carries, a read that failed, or a file or version dfo-apis
    no longer serves, which reads no snapshot. `None` for any other frame, for a `spec_`
    frame whose record does not decode or names no file, for a dataset version the
    record names that dfo-apis answers 404 for, which a verb on `/mcp` rebuilds, for a
    file the snapshot does not list or lists with no facts, and for a manifest that
    cannot be read or states facts outside the contract. The version's own `move_facts` are never read: they are
    another file's facts whenever the files disagree."""
    spec_id, content_version = frame["spec_id"], frame["content_version"]
    if (held := step_facts(frame)) is not None:
        if held.facts is None and spec_id.startswith("spec_"):
            read = await frame_verdict(spec_id, content_version, logger=logger)
            return VersionFrame() if read.version is not None else None
        return held.facts
    if spec_id.startswith("ops_"):
        payload = await _manifest(
            f"/api/datasets/derived/{spec_id}/{content_version}", route=DERIVED_ROUTE
        )
        if isinstance(payload, FrameNotHeld):
            return payload
        return _facts(_member(payload, "move_facts"), pair=(spec_id, content_version))
    if not spec_id.startswith("spec_"):
        return None
    return await _spec_facts(spec_id, content_version)


async def _spec_facts(spec_id: str, content_version: str) -> StatedFacts | None:
    """`stated_facts` of a `spec_` frame, read through its mint record."""
    read = await frame_verdict(spec_id, content_version, logger=logger)
    if read.verdict in REFUSING_VERDICTS:
        return read
    if read.verdict is Verdict.SEND_AS_GIVEN:
        if read.version is not None:
            return VersionFrame()
        # Neither the store nor dfo-apis names the pair, so every verb sends it to
        # dfo-apis as given (`analysis_mcp.runner.tree.root_node`), which reads it or
        # refuses it as not held. The read here asks dfo-apis the same question.
        payload = await _manifest(
            f"/api/datasets/{spec_id}/{content_version}", route=SNAPSHOT_ROUTE
        )
        return payload if isinstance(payload, FrameNotHeld) else None
    # Only a record that reads (`Verdict.READ`) states a frame's rows.
    stated = read.stated
    if stated is None or (digest := stated.record.artifact_digest) is None:
        return None
    held = stated.record.dataset
    payload = await _manifest(
        f"/api/datasets/{held.spec_id}/{held.content_version}", route=SNAPSHOT_ROUTE
    )
    # A verb sent this pair on `/mcp` rebuilds a lost version through its record
    # (`analysis_mcp.server`'s `rebuild_lost_frames`), so a version dfo-apis no longer
    # holds leaves the facts unread, and the frame is no less held.
    if payload is None or isinstance(payload, FrameNotHeld):
        return None
    return _facts(_file_facts(payload, digest), pair=(held.spec_id, held.content_version))


async def _manifest(path: str, *, route: str) -> Mapping[str, Any] | FrameNotHeld | None:
    """The JSON object dfo-apis answers `path` with, `FrameNotHeld` when it answers 404,
    `None` with one warning when it cannot be read."""
    try:
        response = await client_holder.get_client().request(
            "GET", path, route=route, deadline=current_call_deadline()
        )
        payload = response.json()
    except UpstreamError as exc:
        if exc.status == HTTPStatus.NOT_FOUND:
            return FrameNotHeld()
        logger.warning("move facts at %s unread: %s", path, exc)
        return None
    except ValueError as exc:
        logger.warning("move facts at %s unread: %s", path, exc)
        return None
    return payload if isinstance(payload, dict) else None


def _member(payload: Mapping[str, Any] | None, key: str) -> Any:
    return None if payload is None else payload.get(key)


def _file_facts(payload: Mapping[str, Any] | None, digest: str) -> Any:
    """The `move_facts` the snapshot's `artifacts[]` entry of the file `digest` names
    states, `None` when no entry names it or it states none."""
    for entry in _member(payload, "artifacts") or ():
        if isinstance(entry, dict) and entry.get("artifact_digest") == digest:
            return entry.get("move_facts")
    return None


def _facts(stated: Any, *, pair: tuple[str, str]) -> MoveFacts | None:
    """`stated` as `MoveFacts`, `None` for none or, with one warning, for facts outside
    the contract."""
    if stated is None:
        return None
    try:
        return MoveFacts.model_validate(stated)
    except ValidationError:
        logger.warning("move facts of %s/%s outside the contract", *pair)
        return None


def macro_handlers(*, facts_of: FactsOf) -> dict[str, OpHandler]:
    """The handler of each macro, reading each frame's move facts through `facts_of`."""

    def bound(macro: Any) -> OpHandler:
        op = macro.__name__

        async def handler(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
            try:
                return await macro(arguments, _Expansion(op, executor), facts_of)
            except _RefusedError as refused:
                result = refused.result
            if result.child is None:
                return result
            converted = public_refusal(result, name=op)
            envelope = converted.refusal or {}
            # No call of the verb mends such a refusal, so none is named, as for a code
            # the facts state (`harness.public_mcp.ops.stated.PickRefusal`).
            if envelope.get("retry_mode") == RetryMode.DO_NOT_RETRY.value:
                return converted
            verb = DIRECT_VERBS[op]
            # The message states every value `fix` holds, the verb it adds included.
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
    """`rank`, the verb's own handler, with each role word of `rank_by` (`ROLE_WORDS`) sent as
    the column of the frame it names. A frame that cannot be described goes to the verb as
    given, which refuses it in its own words."""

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
                    retry_mode=column.retry_mode,
                    message=f"rank: {column.message}",
                    fix=column.fix,
                )
            columns.append(column)
        return await rank({**arguments, "rank_by": columns}, executor)

    return handler


# ----------------------------------------------------------------------------
# The expansion


class _RefusedError(Exception):
    """A macro stops: `result` is its refusal."""

    def __init__(self, result: OpResult) -> None:
        self.result = result


@dataclass
class _Expansion:
    """The verb calls one macro runs, in order, through `executor`."""

    op: str
    executor: OpExecutor
    ran: list[str] = field(default_factory=list)

    async def run(self, tool: str, arguments: dict[str, Any]) -> OpResult:
        """`tool`'s result, or `_RefusedError` with its refusal, unconverted, when it
        refuses."""
        self.ran.append(tool)
        result = await self.executor.call(tool, arguments)
        if result.ok:
            return result
        raise _RefusedError(replace(result, expansion=tuple(self.ran)))

    def refuse(
        self,
        code: PublicCode,
        message: str,
        fix: dict[str, Any],
        *,
        retry_mode: RetryMode = RetryMode.CORRECT_AND_RETRY,
        upstream_code: str | None = None,
    ) -> _RefusedError:
        """The macro's own refusal, before or between its calls."""
        result = refused_op(
            self.op,
            code=code,
            retry_mode=retry_mode,
            message=f"{self.op}: {message}",
            fix=fix,
        )
        return _RefusedError(
            replace(result, upstream_code=upstream_code, expansion=tuple(self.ran))
        )

    def done(self, result: OpResult, *, divisor: str | None = None) -> OpResult:
        """The macro's result: the last verb's, under the macro's name and expansion,
        with `divisor`, the sentence saying what the share divides by, closing its
        digest."""
        content: Sequence[ContentBlock] = result.content
        if divisor is not None:
            text = "\n".join([result.text, divisor]) if result.text else divisor
            content = [TextContent(type="text", text=text)]
        return replace(result, op=self.op, content=content, expansion=tuple(self.ran))


def _refused(refusal: PickRefusal, exp: _Expansion) -> _RefusedError:
    return exp.refuse(
        refusal.code,
        refusal.message,
        refusal.fix,
        retry_mode=refusal.retry_mode,
        upstream_code=refusal.upstream_code,
    )


def _frame_refusal(frame: Mapping[str, str], read: RecordVerdict, exp: _Expansion) -> _RefusedError:
    """The refusal of the frame `frame` whose record read gave the refusing verdict
    `read` (`harness.public_mcp.ops.answers.record_refusal`)."""
    return _RefusedError(replace(record_refusal(exp.op, frame, read), expansion=tuple(exp.ran)))


async def _facts_over(
    facts_of: FactsOf, frame: Mapping[str, str], exp: _Expansion
) -> MoveFacts | VersionFrame | None:
    """The move facts `facts_of` reads over `frame`, `VersionFrame` for one that states none,
    or the frame's refusal raised when its record read refuses or dfo-apis holds no frame
    under its pair."""
    facts = await facts_of(frame)
    if isinstance(facts, RecordVerdict):
        raise _frame_refusal(frame, facts, exp)
    if isinstance(facts, FrameNotHeld):
        raise _RefusedError(replace(frame_not_held(exp.op, frame), expansion=tuple(exp.ran)))
    return facts


# The analysis verb each expanded macro sends.
_VERB: dict[str, Verb] = {"top_n": "rank", "change_over": "growth", "total_by": "aggregate"}


def expand(op: str, args: Mapping[str, Any], facts: MoveFacts | None) -> PickedCall | PickRefusal:
    """The call the macro `op`, `top_n`, `change_over` or `total_by`, sends for the
    model's `args` over the frame `facts` describe, every argument but the frame, or the
    refusal. `top_n`'s call carries its `limit`.

    Raises:
        ValueError: For any other `op`.
    """
    verb = _VERB.get(op)
    if verb is None:
        raise ValueError(f"{op!r} is no macro that expands to one stated call")
    if facts is None:
        return facts_unavailable(verb)
    stated = menu(facts)
    window = {"window_start": args.get("window_start"), "window_end": args.get("window_end")}
    if op == "top_n":
        picked = choose(
            stated, verb=verb, by=[args["by"]], place_level=args.get("place_level"), **window
        )
        if isinstance(picked, PickedCall):
            limit = int(args.get("n", TopN.model_fields["n"].default))
            picked = replace(picked, arguments={**picked.arguments, "limit": limit})
        return picked
    if op == "change_over":
        by = [] if args.get("by") is None else [args["by"]]
        return choose(stated, verb=verb, by=by, change=args.get("change"), **window)
    return choose(stated, verb=verb, by=args.get("by") or (), place_level=args.get("place_level"))


async def _expanded(args: Mapping[str, Any], exp: _Expansion, facts_of: FactsOf) -> OpResult:
    """Run the call `expand` returns for the macro `exp` runs, or over a `/v2` version the ones
    `version_calls` does, or raise the refusal before any call."""
    frame = args["frame_ref"]
    facts = await _facts_over(facts_of, frame, exp)
    if isinstance(facts, VersionFrame):
        picked = version_calls(exp.op, args, await _frame_view(frame, exp))
    else:
        call = expand(exp.op, args, facts)
        picked = call if isinstance(call, PickRefusal) else (call,)
    if isinstance(picked, PickRefusal):
        raise _refused(picked, exp)
    *firsts, last = picked
    for call in firsts:
        made = await exp.run(call.verb, {"frame_ref": dict(frame), **call.arguments})
        frame = made.frame_ref or frame
    return exp.done(await exp.run(last.verb, {"frame_ref": dict(frame), **last.arguments}))


async def _frame_view(frame: Mapping[str, str], exp: _Expansion) -> FrameView:
    """The dimensions and periods of `frame`, from `describe_frame`."""
    return FrameView.parse(
        frame, _view(await exp.run("describe_frame", {"frame_ref": dict(frame)}))
    )


def _shared(facts: MoveFacts | VersionFrame | None, exp: _Expansion) -> None:
    """Raise the refusal of a `share_of` with no key over the frame `facts` describe,
    which pools every role into one total per period; nothing when it runs, or when
    dfo-apis judges it (`VersionFrame`)."""
    if isinstance(facts, VersionFrame):
        return
    picked = (
        facts_unavailable("share_of") if facts is None else choose(menu(facts), verb="share_of")
    )
    if isinstance(picked, PickRefusal):
        raise _refused(picked, exp)


def _role_column(word: str, facts: MoveFacts | FrameView, exp: _Expansion) -> str:
    """The role column `word` names among the frame's stated roles (`resolve`), or among the
    sides of its view, or its refusal raised."""
    column = (
        side_column(word, facts)
        if isinstance(facts, FrameView)
        else resolve(word, [role.column for role in facts.roles or ()])
    )
    if isinstance(column, PickRefusal):
        raise _refused(column, exp)
    return column


# ----------------------------------------------------------------------------
# The macros


async def top_n(args: Mapping[str, Any], exp: _Expansion, facts_of: FactsOf) -> OpResult:
    return await _expanded(args, exp, facts_of)


async def change_over(args: Mapping[str, Any], exp: _Expansion, facts_of: FactsOf) -> OpResult:
    return await _expanded(args, exp, facts_of)


async def total_by(args: Mapping[str, Any], exp: _Expansion, facts_of: FactsOf) -> OpResult:
    return await _expanded(args, exp, facts_of)


async def share_of_total(args: Mapping[str, Any], exp: _Expansion, facts_of: FactsOf) -> OpResult:
    frame = dict(args["frame_ref"])
    facts = await _facts_over(facts_of, frame, exp)
    if facts is None:
        raise _refused(facts_unavailable("share_of"), exp)
    part = args["part"]
    if not isinstance(part, Mapping) or len(part) != 1:
        raise exp.refuse(
            "part_invalid", "part names one party as {role: id}.", {"part": {"donor": "…"}}
        )
    ((role, member),) = part.items()
    stated = await _frame_view(frame, exp) if isinstance(facts, VersionFrame) else facts
    side = _role_column(args["over"], stated, exp)
    if _role_column(role, stated, exp) != side:
        raise exp.refuse(
            "part_outside_side",
            f"part's role {role!r} names another side than over={args['over']!r} ({side}).",
            {"over": side},
        )
    share = {"frame_ref": frame, "numerator_entity": {side: member}}
    whole = args.get("whole_frame_ref")
    if whole is not None:
        _pooled(facts, await _facts_over(facts_of, dict(whole), exp), exp)
        result = await exp.run("share_of", {**share, "denominator_frame_ref": dict(whole)})
        return exp.done(result, divisor="The total is the frame passed as whole_frame_ref.")
    kept: OpResult | None = None
    if isinstance(stated, FrameView):
        wholes = await _marked_wholes(stated, frame, side, exp)
    else:
        wholes, kept = await _whole_totals(frame, side, exp)
    if len(wholes) > 1:
        raise exp.refuse(
            "whole_ambiguous",
            f"The frame holds {len(wholes)} whole totals of {role_nouns(side)[1]}: "
            f"{', '.join(wholes)}. "
            "Filter the one that is the whole into its own step and pass it as "
            "whole_frame_ref.",
            {"wholes": wholes},
        )
    if wholes and kept is None:
        kept = await exp.run("filter", _keeping(frame, side, wholes))
    if wholes and kept is not None and kept.frame_ref is not None:
        whole_frame = dict(kept.frame_ref)
        whole_facts = (
            kept.facts if kept.facts is not None else await _facts_over(facts_of, whole_frame, exp)
        )
        _pooled(facts, whole_facts, exp)
        result = await exp.run("share_of", {**share, "denominator_frame_ref": whole_frame})
        label = await _label(wholes[0], side)
        return exp.done(
            result, divisor=f"The total is {label}, the group total the source publishes."
        )
    _shared(facts, exp)
    result = await exp.run("share_of", share)
    noun = role_nouns(side)[0]
    return exp.done(
        result,
        divisor=f"The total is the sum of every {noun} in the data, leaving out group "
        "totals, so it can differ from the total the source publishes.",
    )


async def _label(value: str, column: str) -> str:
    """`value`'s label in `column`, read from the graph, else `value` itself."""
    labels = await label_cells(
        [(column, value)],
        read_nodes=read_graph_nodes,
        entity_columns=(column,),
        expected=(DerivedUnread,),
    )
    return labels.label(column, value) or value


def _pooled(
    part: MoveFacts | VersionFrame, whole: MoveFacts | VersionFrame | None, exp: _Expansion
) -> None:
    """Raise the refusal of a `share_of` over a denominator frame, which pools the part
    over the frame being divided and the whole over its own: both sums must run, the
    part's refusal first."""
    _shared(part, exp)
    _shared(whole, exp)


async def _marked_wholes(
    view: FrameView, frame: Mapping[str, str], side: str, exp: _Expansion
) -> list[str]:
    """The whole totals `side` holds in the frame of a `/v2` dataset version `view` describes,
    read from its rows: a derived dataset's `filter` names members and not their kind."""
    whole = view.dimensions.get(f"{side}_party_whole")
    if whole is None or "true" not in whole.values:
        return []

    def marked(held: FrameRows) -> list[str]:
        columns = (side, f"{side}_party_kind", f"{side}_party_whole")
        rows = zip(*(held.frame.column(name).to_pylist() for name in columns), strict=True)
        return sorted({member for member, kind, cell in rows if (kind, cell) == ("total", "true")})

    wholes = await read_frame(frame, marked)
    if not isinstance(wholes, FrameUnread):
        return wholes
    if wholes.passes:
        busy = RecordVerdict(verdict=Verdict.RETRY, service="frame-store")
        raise _frame_refusal(frame, busy, exp)
    raise _RefusedError(replace(frame_not_held(exp.op, frame), expansion=tuple(exp.ran)))


def _keeping(frame: Mapping[str, str], side: str, members: Sequence[str]) -> dict[str, Any]:
    """The arguments of the `filter` that keeps the rows of `members` on `side`."""
    predicate = {"kind": "category_match", "column": side, "values": list(members)}
    return {"frame_ref": dict(frame), "predicates": [predicate]}


async def _whole_totals(
    frame: Mapping[str, str], side: str, exp: _Expansion
) -> tuple[list[str], OpResult | None]:
    """The whole totals `side` holds, `{side}_party_kind` `total` and
    `{side}_party_whole` `true`, and the `filter` result keeping only their rows; none
    when the frame marks no whole total on that side."""
    view = _view(await exp.run("describe_frame", {"frame_ref": dict(frame)}))
    dimensions = {d.get("name"): d for d in view.get("dimensions") or () if isinstance(d, dict)}
    marked = dimensions.get(f"{side}_party_whole") or {}
    if "true" not in (marked.get("values") or ()):
        return [], None
    kept = await exp.run(
        "filter",
        {
            "frame_ref": dict(frame),
            "predicates": [
                {"kind": "category_match", "column": f"{side}_party_kind", "values": ["total"]},
                {"kind": "category_match", "column": f"{side}_party_whole", "values": ["true"]},
            ],
        },
    )
    if kept.frame_ref is None:
        return [], None
    listed = _view(
        await exp.run("describe_frame", {"frame_ref": dict(kept.frame_ref), "dimension": side})
    )
    return [str(value) for value in listed.get("values") or ()], kept


def _view(result: OpResult) -> dict[str, Any]:
    """The `describe_frame` view a reply carries in `structuredContent`, empty for none."""
    view = result.structured_content
    return dict(view) if isinstance(view, Mapping) else {}
