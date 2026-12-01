"""The four `run_steps` macros, each a handler that runs analysis verbs in order.

A macro writes the verb calls a model gets wrong by hand, and takes every argument
that decides a number from the move facts dfo-apis states over its frame
(`common.move_facts.MoveFacts`), read through a `FactsOf` such as `stated_facts`, which
takes an earlier step's facts from its result and any other frame's from dfo-apis:

- `top_n` runs the stated `rank` of its side (`MoveFacts.stated_calls`): the call's
  `aggregation` and window, with `limit` set to `n`. A window the model names replaces
  the stated one. A side with no stated rank gets no `aggregation`, so the engine ranks
  one row per entity or refuses; with no window named it ranks the latest period, or
  the one span a frame of span rows holds.
- `change_over` runs one `growth` over the window the model names. The side is `by`
  when named, else the stated growth's `entity_by`, and `change` is the model's, else
  the stated growth's. A root of several StatVars is read summed by dfo-apis before the
  growth (its summed read), which refuses `rollup_not_summable` where the sum does not
  hold, so the macro sends no sum of its own.
- `total_by` runs one `aggregate` sum per period, grouped by at most one side, and
  only the grouping the facts state runs: `sum_all` null for `group_by=["time_period"]`,
  the side's `MoveRole.sum_over` null for `[side, "time_period"]`. The facts state their
  codes for `aggregation="sum"` and no other, so that is the aggregation it sends.
- `share_of_total` runs one `share_of` of the part over its side's whole. An explicit
  `whole_frame_ref` is the whole. Otherwise the macro reads the frame's dimensions
  (`describe_frame`): when its side marks a whole total (`{side}_party_kind` `total`
  and `{side}_party_whole` `true`), a `filter` keeps those rows; one whole total is the
  denominator frame, and several refuse `whole_ambiguous`, listing them. With none, the
  whole is the sum of the side's parties and residuals, group totals left out, as
  `share_of` sums a side. The digest's last line names the divisor.

`total_by` and `share_of_total` sum across entities, so each runs only on a frame whose
facts state `additive_across_entities` true and were checked (`checked` true), and
only where the facts state that the sum runs: `total_by` its grouping's code, as above,
and `share_of_total` the sum over every role (`sum_all` null). A frame whose facts
cannot be read, such as a derived frame no stored analysis answer states facts for,
refuses `facts_unavailable`; facts that leave additivity, the checks or the grouping's
sum unstated refuse `sum_unstated`; facts stating the values do not add refuse
`sum_not_additive`; and a stated sum code that refuses is the macro's refusal, each
before any verb runs. `facts_unavailable` and `sum_unstated` name the verb to call
directly.

Each result's `expansion` names the tools the macro ran, in order. A verb's refusal is
the macro's, with the verb's code, retry mode and fix, the macro's own arguments under
`fix.accepted`, and `path` naming the call that refused, `top_n.expansion[0](rank)`;
its `expansion` keeps every tool run up to and including the one that refused.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from common.call_limit import current_call_deadline
from common.materialisation.holder import frame_mint_record
from common.move_facts import UNREAD_CODE, MoveFacts, StatedCall
from common.refusal import RetryMode
from data_mcp import client_holder
from data_mcp.errors import UpstreamError
from mcp.types import ContentBlock, TextContent
from pydantic import BaseModel, ValidationError

from harness.mcp_v2.catalogue import ChangeOver, ShareOfTotal, TopN, TotalBy
from harness.mcp_v2.ops import OpExecutor, OpHandler, OpResult, refused_op
from harness.mcp_v2.roles import ROLE_WORDS
from harness.mcp_v2.steps import FactsOf, step_facts

logger = logging.getLogger(__name__)

# The aggregation the facts' sum codes are stated for: `MoveFacts.sum_all` and
# `MoveRole.sum_over` are the codes of an `aggregate` with `aggregation="sum"`.
STATED_SUM = "sum"
# The window a ranking reads when neither the model nor the facts name one.
LATEST = {"anchor": "latest", "offset": 0}
TIME_PERIOD = "time_period"

# dfo-apis' snapshot of one dataset version, which states the move facts of each file
# it lists and, when they agree, of the version.
SNAPSHOT_ROUTE = "/api/datasets/{id}/{content_version}"
# dfo-apis' manifest of one derived frame, which states the move facts the analysis
# answer that computed it stated, `null` when none did.
DERIVED_ROUTE = "/api/datasets/derived/{ops_id}/{ocv}"


async def stated_facts(frame: Mapping[str, str]) -> MoveFacts | None:
    """The move facts over the frame `frame` names.

    A frame an earlier step of the plan produced reads the facts that step's result
    carried (`harness.mcp_v2.steps.step_facts`), with no call. Any other frame reads them
    from dfo-apis:

    - an `ops_` frame from its derived manifest (`DERIVED_ROUTE`), whose `move_facts`
      the newest stored analysis answer naming the pair stated;
    - a `spec_` frame from the snapshot (`SNAPSHOT_ROUTE`) of the dataset version its
      mint record names (`common.materialisation.frame_mint_record`), since a frame
      `get_data` fetched with columns or a party-total cut is held under a pair apis
      never stored. The facts are those of the listed file the record names by
      `artifact_digest`, as the snapshot states them on its entry, else the version's
      own `move_facts`, which an apis that states no file's facts serves alone.

    `None` when dfo-apis states none, and for a manifest that cannot be read or states
    facts outside the contract."""
    if (held := step_facts(frame)) is not None:
        return held
    spec_id, content_version = frame["spec_id"], frame["content_version"]
    if spec_id.startswith("ops_"):
        payload = await _manifest(
            f"/api/datasets/derived/{spec_id}/{content_version}", route=DERIVED_ROUTE
        )
        return _facts(_member(payload, "move_facts"), pair=(spec_id, content_version))
    if not spec_id.startswith("spec_"):
        return None
    record = await frame_mint_record(spec_id, content_version, logger=logger)
    digest = None
    if record is not None:
        spec_id, content_version = record.dataset.spec_id, record.dataset.content_version
        digest = record.artifact_digest
    payload = await _manifest(f"/api/datasets/{spec_id}/{content_version}", route=SNAPSHOT_ROUTE)
    stated = _file_facts(payload, digest)
    if stated is None:
        stated = _member(payload, "move_facts")
    return _facts(stated, pair=(spec_id, content_version))


async def _manifest(path: str, *, route: str) -> Mapping[str, Any] | None:
    """The JSON object dfo-apis answers `path` with, `None` with one warning when it
    cannot be read."""
    try:
        response = await client_holder.get_client().request(
            "GET", path, route=route, deadline=current_call_deadline()
        )
        payload = response.json()
    except (UpstreamError, ValueError) as exc:
        logger.warning("move facts at %s unread: %s", path, exc)
        return None
    return payload if isinstance(payload, dict) else None


def _member(payload: Mapping[str, Any] | None, key: str) -> Any:
    return None if payload is None else payload.get(key)


def _file_facts(payload: Mapping[str, Any] | None, digest: str | None) -> Any:
    """The `move_facts` the snapshot's `artifacts[]` entry of the file `digest` names
    states, `None` when no entry names it or it states none."""
    if digest is None:
        return None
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
        async def handler(arguments: Mapping[str, Any], executor: OpExecutor) -> OpResult:
            try:
                return await macro(arguments, _Expansion(macro.__name__, executor), facts_of)
            except _RefusedError as refused:
                return refused.result

        return handler

    return {
        macro.__name__: bound(macro) for macro in (top_n, change_over, total_by, share_of_total)
    }


# ----------------------------------------------------------------------------
# The expansion


_SCHEMAS: dict[str, type[BaseModel]] = {
    "top_n": TopN,
    "change_over": ChangeOver,
    "total_by": TotalBy,
    "share_of_total": ShareOfTotal,
}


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
        """`tool`'s result, or `_RefusedError` with the macro's refusal when it refuses."""
        index = len(self.ran)
        self.ran.append(tool)
        result = await self.executor.call(tool, arguments)
        if result.ok:
            return result
        path = f"{self.op}.expansion[{index}]({tool})"
        refusal = dict(result.refusal or {})
        refusal["message"] = f"{path}: {refusal.get('message') or result.code}"
        refusal["fix"] = {**(refusal.get("fix") or {}), "accepted": self.accepted}
        refusal["path"] = path
        refusal["expanded_call"] = {"tool": tool, "arguments": arguments}
        raise _RefusedError(replace(result, op=self.op, refusal=refusal, expansion=tuple(self.ran)))

    def refuse(self, code: str, message: str, fix: dict[str, Any]) -> _RefusedError:
        """The macro's own refusal, before or between its calls."""
        result = refused_op(
            self.op,
            code=code,
            retry_mode=RetryMode.CORRECT_AND_RETRY,
            message=f"{self.op}: {message}",
            fix={**fix, "accepted": self.accepted},
        )
        refusal = {**(result.refusal or {}), "path": self.op}
        return _RefusedError(replace(result, refusal=refusal, expansion=tuple(self.ran)))

    def done(self, result: OpResult, *, divisor: str | None = None) -> OpResult:
        """The macro's result: the last verb's, under the macro's name and expansion,
        with `divisor` as the digest's last line."""
        content: Sequence[ContentBlock] = result.content
        if divisor is not None:
            content = [*content, TextContent(type="text", text=f"Divisor: {divisor}")]
        return replace(result, op=self.op, content=content, expansion=tuple(self.ran))

    @property
    def accepted(self) -> list[str]:
        return list(_SCHEMAS[self.op].model_fields)


def _column(word: str, facts: MoveFacts | None, exp: _Expansion) -> str:
    """The column `word` names: a role word's first column among the frame's stated
    roles, the word itself when it is a stated role or no role word, and a role word's
    one column when the roles are not stated."""
    roles = [role.column for role in facts.roles] if facts and facts.roles else None
    candidates = ROLE_WORDS.get(word.lower())
    if candidates is None or (roles is not None and word in roles):
        return word
    if roles is not None:
        for column in candidates:
            if column in roles:
                return column
        raise exp.refuse(
            "role_unresolved",
            f"{word!r} names none of this frame's sides: {', '.join(roles)}.",
            {"columns": roles},
        )
    if len(candidates) == 1:
        return candidates[0]
    raise exp.refuse(
        "role_unresolved",
        f"{word!r} can name {', '.join(candidates)}; name the column.",
        {"columns": list(candidates)},
    )


def _stated(facts: MoveFacts | None, verb: str) -> list[StatedCall]:
    return [call for call in (facts.stated_calls if facts else ()) if call.verb == verb]


def _ranks(call: StatedCall, column: str) -> bool:
    rank_by = call.arguments.get("rank_by")
    return rank_by in ([column], column)


def _single_span(facts: MoveFacts | None) -> bool:
    """Whether every row covers one span period, such as 2015/2022."""
    periods = facts.periods if facts else None
    return bool(periods and periods.count == 1 and periods.first and "/" in periods.first)


def _maybe(arguments: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {**arguments, **{k: v for k, v in extra.items() if v is not None}}


def _sums(facts: MoveFacts | None, exp: _Expansion, *, verb: str) -> MoveFacts:
    """`facts` when they state a sum across entities is a total, else the refusal.
    `verb` is the analysis verb a model can call itself in the macro's place."""
    if facts is None:
        raise exp.refuse(
            "facts_unavailable",
            "No move facts can be read for this frame, so whether its values add up "
            f"across entities is unknown and it sums nothing. Call {verb} directly, "
            "where the call states the sum it makes.",
            {"op": verb},
        )
    if facts.additive_across_entities is None:
        raise exp.refuse(
            "sum_unstated",
            "dfo-apis states no fact on whether this frame's values add up across "
            f"entities, so it sums nothing. Call {verb} directly, where the call states "
            "the sum it makes.",
            {"op": verb},
        )
    if facts.additive_across_entities is not True:
        raise exp.refuse(
            "sum_not_additive",
            "This frame's values do not add up across entities, such as rates or "
            "shares, so a total of them means nothing.",
            {},
        )
    if facts.checked is not True:
        raise exp.refuse(
            "sum_unstated",
            "dfo-apis did not check which sums run over this frame, so it sums nothing. "
            f"Call {verb} directly, where the call states the sum it makes.",
            {"op": verb},
        )
    return facts


def _stated_sum(facts: MoveFacts, sides: Sequence[str], exp: _Expansion, *, verb: str) -> None:
    """Return when the facts state that a sum grouped by `sides` and the period runs:
    `sum_all` null with no side, the side's `MoveRole.sum_over` null with one. Raise the
    refusal otherwise: `sum_unstated` for a grouping no fact states, such as two sides,
    and the stated code for a sum that refuses."""
    code: str | None = UNREAD_CODE
    if not sides:
        code = facts.sum_all
    elif len(sides) == 1:
        role = next((r for r in facts.roles or () if r.column == sides[0]), None)
        code = UNREAD_CODE if role is None else role.sum_over
    if code is None:
        return
    grouping = ", ".join([*sides, TIME_PERIOD])
    if code == UNREAD_CODE:
        raise exp.refuse(
            "sum_unstated",
            f"dfo-apis states no fact on whether a sum grouped by {grouping} runs over "
            f"this frame, so it sums nothing. Call {verb} directly, where the call states "
            "the sum it makes.",
            {"op": verb},
        )
    raise exp.refuse(
        code,
        f"dfo-apis states that a sum over this frame grouped by {grouping} refuses {code}.",
        {},
    )


# ----------------------------------------------------------------------------
# The macros


async def top_n(args: Mapping[str, Any], exp: _Expansion, facts_of: FactsOf) -> OpResult:
    frame = args["frame_ref"]
    facts = await facts_of(frame)
    column = _column(args["by"], facts, exp)
    stated = next((c for c in _stated(facts, "rank") if _ranks(c, column)), None)
    start, end = args.get("window_start"), args.get("window_end")
    window: dict[str, Any] = {}
    if start is not None or end is not None:
        window = {"window_start": start or end, "window_end": end or start}
    elif stated is not None:
        window = {k: stated.arguments[k] for k in ("window_start", "window_end")}
    elif not _single_span(facts):
        window = {"window_start": LATEST, "window_end": LATEST}
    rank = _maybe(
        {"frame_ref": dict(frame), "rank_by": [column]},
        aggregation=stated.arguments.get("aggregation") if stated else None,
        **window,
        limit=int(args.get("n", 10)),
        place_level=args.get("place_level"),
    )
    return exp.done(await exp.run("rank", rank))


async def change_over(args: Mapping[str, Any], exp: _Expansion, facts_of: FactsOf) -> OpResult:
    frame = args["frame_ref"]
    facts = await facts_of(frame)
    stated = next(iter(_stated(facts, "growth")), None)
    entity_by = (
        [_column(args["by"], facts, exp)]
        if args.get("by")
        else (stated.arguments.get("entity_by") if stated else None)
    )
    growth = _maybe(
        {
            "frame_ref": dict(frame),
            "window_start": args["window_start"],
            "window_end": args["window_end"],
        },
        entity_by=entity_by,
        change=args.get("change") or (stated.arguments.get("change") if stated else None),
    )
    return exp.done(await exp.run("growth", growth))


async def total_by(args: Mapping[str, Any], exp: _Expansion, facts_of: FactsOf) -> OpResult:
    frame = args["frame_ref"]
    facts = _sums(await facts_of(frame), exp, verb="aggregate")
    sides = [_column(word, facts, exp) for word in args.get("by") or ()]
    _stated_sum(facts, sides, exp, verb="aggregate")
    aggregate = _maybe(
        {
            "frame_ref": dict(frame),
            "aggregation": STATED_SUM,
            "group_by": [*sides, TIME_PERIOD],
        },
        place_level=args.get("place_level"),
    )
    return exp.done(await exp.run("aggregate", aggregate))


async def share_of_total(args: Mapping[str, Any], exp: _Expansion, facts_of: FactsOf) -> OpResult:
    frame = dict(args["frame_ref"])
    facts = _sums(await facts_of(frame), exp, verb="share_of")
    _stated_sum(facts, (), exp, verb="share_of")
    part = args["part"]
    if not isinstance(part, Mapping) or len(part) != 1:
        raise exp.refuse(
            "part_invalid", "part names one party as {role: id}.", {"part": {"donor": "…"}}
        )
    ((role, member),) = part.items()
    side = _column(args["over"], facts, exp)
    if _column(role, facts, exp) != side:
        raise exp.refuse(
            "part_outside_side",
            f"part's role {role!r} names another side than over={args['over']!r} ({side}).",
            {"over": side},
        )
    share = {"frame_ref": frame, "numerator_entity": {side: member}}
    whole = args.get("whole_frame_ref")
    if whole is not None:
        result = await exp.run("share_of", {**share, "denominator_frame_ref": dict(whole)})
        return exp.done(result, divisor=f"the frame given as whole_frame_ref, {whole['spec_id']}.")
    wholes, whole_frame = await _whole_totals(frame, side, exp)
    if len(wholes) > 1:
        raise exp.refuse(
            "whole_ambiguous",
            f"The frame holds {len(wholes)} whole totals of {side}: {', '.join(wholes)}. "
            "Filter the one that is the whole into its own step and pass it as "
            "whole_frame_ref.",
            {"wholes": wholes},
        )
    if wholes and whole_frame is not None:
        result = await exp.run("share_of", {**share, "denominator_frame_ref": whole_frame})
        return exp.done(result, divisor=f"{wholes[0]}, the whole total of {side}.")
    result = await exp.run("share_of", share)
    return exp.done(
        result,
        divisor=f"the sum of the frame's {side} parties and residuals, group totals "
        "left out; it can differ from the total the source publishes.",
    )


async def _whole_totals(
    frame: Mapping[str, str], side: str, exp: _Expansion
) -> tuple[list[str], Mapping[str, str] | None]:
    """The whole totals `side` holds, `{side}_party_kind` `total` and
    `{side}_party_whole` `true`, and the frame keeping only their rows; none when the
    frame marks no whole total on that side."""
    view = _json(await exp.run("describe_frame", {"frame_ref": dict(frame)}))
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
    listed = _json(
        await exp.run("describe_frame", {"frame_ref": dict(kept.frame_ref), "dimension": side})
    )
    return [str(value) for value in listed.get("values") or ()], kept.frame_ref


def _json(result: OpResult) -> dict[str, Any]:
    try:
        value = json.loads(result.text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}
