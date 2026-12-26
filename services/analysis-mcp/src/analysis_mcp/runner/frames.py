"""Select calculation inputs for the legacy runner or v2 derived datasets."""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any

from common.apis.errors import ApisCallError
from common.apis.parsers import problem_json, retry_after_s, segment, stored_dataset, text
from common.apis.v2_problem import read_v2_problem
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_verdict import Verdict, frame_verdict
from common.mcp.allowance import ALLOWANCE_EXHAUSTED, allowance_named
from common.mcp.refusal import relayed_problem
from dfo_analysis_engine.vocabulary.place_type import PLACE_ROLE, TYPED_ROLES, type_column

from analysis_mcp.derive.refusals import refusal_of_failure
from analysis_mcp.derive.run import Read
from analysis_mcp.derive.sources import together
from analysis_mcp.errors.refusal import ToolRefusal
from analysis_mcp.opspec.identity import OpSpecVariant
from analysis_mcp.opspec.models import AggregateOpSpec, RankOpSpec
from analysis_mcp.runner.derived import runner_holder
from analysis_mcp.runner.refusals import record_refusal

logger = logging.getLogger(__name__)

# The content_version a bare `spec_id` argument is held under until the runner reads
# the Spec (`newest_ref`). It names no version: `verb_tree` sends the Spec root in
# its place, so it reaches no request.
_NEWEST = "cv_" + "0" * 32


def newest_ref(spec_id: str) -> FrameRef:
    """The pair a bare `spec_id` argument is held under in an op-spec."""
    return FrameRef(spec_id=spec_id, content_version=_NEWEST)


# The `/v2` dataset read (route 6), which answers 200 for a `/v2` dataset id alone: an
# identity version 1 id dfo-apis maps answers 308, and one it does not hold 404
# `dataset_unknown` (`not_found` for an id no dataset id can be) or 410
# `dataset_not_carried_over`.
_V2_DATASET_PATH = "/v2/datasets/{spec_id}"
# The answers of route 6 that say the id is no `/v2` dataset, by status and problem code.
_NOT_A_V2_DATASET = frozenset(
    {
        (HTTPStatus.NOT_FOUND, "dataset_unknown"),
        (HTTPStatus.NOT_FOUND, "not_found"),
        (HTTPStatus.GONE, "dataset_not_carried_over"),
    }
)


@dataclass(frozen=True, kw_only=True)
class V2Frames:
    """The frames of a call that reads `/v2` datasets alone, by the pair its op-spec holds:
    what each was read from (`analysis_mcp.derive.run.Read`)."""

    versions: Mapping[tuple[str, str], Read]


@dataclass(frozen=True, kw_only=True)
class LegacyFrames:
    """The input that selects the legacy analysis runner."""

    first: FrameRef


async def analysis_frames(
    op_spec: OpSpecVariant,
    *,
    newest: Collection[str],
    results: Collection[FrameRef] = (),
) -> V2Frames | LegacyFrames | ToolRefusal:
    """Select the calculation client from its input references and their mint records.

    References produced by earlier steps of the same calculation need no lookup.
    Mixed inputs and unresolved lookups refuse before either calculation client runs.
    """
    refs = {
        (ref.spec_id, ref.content_version): ref
        for _, ref in op_spec
        if isinstance(ref, FrameRef) and ref not in results
    }
    placed = await together(_placed(ref, newest=newest) for ref in refs.values())
    versions: dict[tuple[str, str], Read] = {}
    older: list[FrameRef] = []
    for (pair, ref), (read, refusal) in zip(refs.items(), placed, strict=True):
        if refusal is not None:
            return refusal
        if read is None:
            older.append(ref)
        else:
            versions[pair] = read
    if versions and older:
        return ToolRefusal.frames_of_two_kinds(
            spec_id=older[0].spec_id, bare=older[0].spec_id in newest
        )
    return LegacyFrames(first=older[0]) if older else V2Frames(versions=versions)


def _bare(ref: FrameRef, newest: Collection[str]) -> bool:
    """Whether `ref` stands for a bare dataset id of `newest` (`newest_ref`)."""
    return ref.spec_id in newest and ref == newest_ref(ref.spec_id)


async def _placed(
    ref: FrameRef, *, newest: Collection[str]
) -> tuple[Read | None, ToolRefusal | None]:
    """What `ref` was read from where it is a `/v2` frame, else `None`, with the refusal of a
    read that could not tell."""
    if _bare(ref, newest):
        dataset = await _v2_dataset(ref.spec_id)
        return (None, dataset) if isinstance(dataset, ToolRefusal) else (dataset, None)
    if ref.spec_id.startswith("spec_") and ref.content_version.startswith("cv_"):
        v2_enabled = runner_holder.get().v2_graph_enabled
        read = await frame_verdict(
            ref.spec_id, ref.content_version, logger=logger, v2_enabled=v2_enabled
        )
        if read.verdict in {Verdict.GONE, Verdict.REVOKED}:
            # Only the legacy name lookup returns these verdicts. Its runner adapter
            # preserves the lost-frame refusal and the rebuild note.
            return None, None
        if v2_enabled and (
            read.verdict is Verdict.UNDECODABLE
            or (read.verdict is Verdict.SEND_AS_GIVEN and read.version is None and not read.legacy)
        ):
            return None, ToolRefusal.frame_not_held(
                spec_id=ref.spec_id, content_version=ref.content_version
            )
        return read.version, record_refusal(ref, read, rebuilding=False)
    if ref.spec_id.startswith("ops_") and ref.content_version.startswith("ocv_"):
        return None, None
    return None, ToolRefusal.frame_not_held(
        spec_id=ref.spec_id, content_version=ref.content_version
    )


async def _v2_dataset(spec_id: str) -> Mapping[str, Any] | ToolRefusal | None:
    """The stored `/v2` dataset a bare `spec_id` argument names.

    A mapped or uncarried v1 id selects the old Spec reader. An unknown bare
    id is also sent to that reader when operating in rollback mode.

    Any other answer refuses: a read that got no answer, a 429 or 5xx retryably, an
    answer with no problem code, such as the 404 of a dfo-apis that mounts no `/v2`
    dataset routes or a 401 from in front of one, as a fault of this deployment no
    retry mends, and any other problem under its own code with the `action` it states and its
    detail fenced (`common.mcp.refusal.relayed_problem`)."""
    answer = await runner_holder.get().get(_V2_DATASET_PATH.format(spec_id=segment(spec_id)))
    if isinstance(answer, ToolRefusal):
        return answer
    status = answer.status_code
    if status == HTTPStatus.OK:
        try:
            return stored_dataset(answer)
        except ApisCallError as unusable:
            return refusal_of_failure(unusable)
    if status == HTTPStatus.PERMANENT_REDIRECT:
        return None
    problem = read_v2_problem(
        answer.content, status=status, retry_after=answer.headers.get("Retry-After")
    )
    if problem is not None:
        problem = relayed_problem(problem)
        code, detail = problem.code, problem.detail
    else:
        # A dfo-apis that mounts no `/v2` route may answer an earlier apis problem.
        stated = problem_json(answer) or {}
        code, detail = text(stated.get("code")), text(stated.get("detail"))
    if (status, code) in _NOT_A_V2_DATASET and (
        code == "dataset_not_carried_over" or not runner_holder.get().v2_graph_enabled
    ):
        return None
    transient = (
        problem.retryable
        if problem is not None
        else status == HTTPStatus.TOO_MANY_REQUESTS or status >= HTTPStatus.INTERNAL_SERVER_ERROR
    )
    misconfigured = code is None
    stated_wait = None if problem is None else problem.retry_after_s
    wait = retry_after_s(answer) if stated_wait is None else stated_wait
    if misconfigured and not transient:
        detail = (
            f"dfo-apis answered {status} to GET {_V2_DATASET_PATH}, so this deployment "
            "cannot tell a /v2 dataset id from a version 1 one; check DFO_APIS_URL, its "
            "/v2 dataset routes and this service's credential"
        )
        logger.error("%s", detail)
    elif detail is None:
        detail = code or f"dfo-apis answered {status}"
    return (
        ToolRefusal.allowance_exhausted(
            allowance=None if problem is None else allowance_named(problem.params), wait_s=wait
        )
        if code == ALLOWANCE_EXHAUSTED
        else ToolRefusal.upstream_error(
            upstream_code=code,
            detail=detail,
            retry_after_s=wait if transient else None,
            service_failure=transient or misconfigured,
            action=None if problem is None else problem.action,
        )
    )


def place_role(keys: tuple[str, ...]) -> str:
    """The role whose places a `place_level` step keeps on a side keyed by `keys`."""
    return next((key for key in keys if key in TYPED_ROLES), PLACE_ROLE)


def side_keys(op_spec: OpSpecVariant) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The columns `op_spec` keys `data` and `other` by. A rank keys by `rank_by`, then
    `partition_by`, so a rank of keys with no place keeps the partitions' places."""
    if isinstance(op_spec, RankOpSpec):
        keys = (*op_spec.rank_by, *op_spec.partition_by)
        return keys, keys
    if isinstance(op_spec, AggregateOpSpec):
        return op_spec.group_by, op_spec.group_by
    numerator_by: tuple[str, ...] = getattr(op_spec, "numerator_by", ())
    denominator_by: Mapping[str, str] = getattr(op_spec, "denominator_by", {})
    if not denominator_by:
        # A pooled denominator, which no column keys.
        return numerator_by, ()
    return numerator_by, tuple(denominator_by.get(key, key) for key in numerator_by)


def place_level_columns(op_spec: OpSpecVariant) -> frozenset[str]:
    """The columns the `place_level` steps of a call of `op_spec` read."""
    return frozenset(type_column(place_role(keys)) for keys in side_keys(op_spec))
