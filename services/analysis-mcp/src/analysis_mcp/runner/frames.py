"""Read which `/v2` version each input frame of a calculation was read from."""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from dataclasses import replace
from http import HTTPStatus
from typing import Any

import httpx2
from common.apis.errors import ApisCallError, LiveApisNotConfigured
from common.apis.frame_reference import DATASET_ROUTE, OPS_ID, redirected_dataset
from common.apis.parsers import invalid, problem_json, retry_after_s, segment, stored_dataset, text
from common.apis.v2_problem import read_v2_problem
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_verdict import frame_verdict
from common.mcp.allowance import ALLOWANCE_EXHAUSTED, allowance_named
from common.mcp.refusal import relayed_problem
from dfo_analysis_engine.vocabulary.place_type import PLACE_ROLE, TYPED_ROLES, type_column

from analysis_mcp.derive.refusals import refusal_of_failure
from analysis_mcp.derive.run import Read, SavedRead
from analysis_mcp.derive.sources import derived_apis_holder, together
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
_V2_DATASET_PATH = DATASET_ROUTE


type Reads = Mapping[tuple[str, str], Read]
"""What each input frame of a call was read from, by the pair its op-spec holds."""


async def analysis_frames(
    op_spec: OpSpecVariant,
    *,
    newest: Collection[str],
    results: Collection[FrameRef] = (),
) -> Reads | ToolRefusal:
    """What each input frame of `op_spec` was read from, or the refusal of the first that
    could not be placed. References produced by earlier steps of the same calculation
    (`results`) need no lookup."""
    refs = {
        (ref.spec_id, ref.content_version): ref
        for _, ref in op_spec
        if isinstance(ref, FrameRef) and ref not in results
    }
    placed = await together(_placed(ref, newest=newest) for ref in refs.values())
    versions: dict[tuple[str, str], Read] = {}
    for pair, read in zip(refs, placed, strict=True):
        if isinstance(read, ToolRefusal):
            return read
        versions[pair] = read
    return versions


def _bare(ref: FrameRef, newest: Collection[str]) -> bool:
    """Whether `ref` stands for a bare dataset id of `newest` (`newest_ref`)."""
    return ref.spec_id in newest and ref == newest_ref(ref.spec_id)


async def _placed(ref: FrameRef, *, newest: Collection[str]) -> Read | ToolRefusal:
    """What `ref` was read from, or the refusal of a frame no `/v2` version stands for."""
    if _bare(ref, newest):
        return await _v2_dataset(ref.spec_id)
    if ref.spec_id.startswith("spec_") and ref.content_version.startswith("cv_"):
        return await _placed_spec_version(ref)
    if ref.spec_id.startswith("ops_") and ref.content_version.startswith("ocv_"):
        return await _saved_version(ref)
    return ToolRefusal.frame_not_held(spec_id=ref.spec_id, content_version=ref.content_version)


async def _placed_spec_version(ref: FrameRef) -> Read | ToolRefusal:
    read = await frame_verdict(ref.spec_id, ref.content_version, logger=logger)
    if read.version is not None:
        return read.version
    if read.needs_saved_reference:
        return await _saved_version(ref)
    refusal = (
        None if read.reason == "version_unverified" else record_refusal(ref, read, rebuilding=False)
    )
    return refusal or ToolRefusal.frame_not_held(
        spec_id=ref.spec_id, content_version=ref.content_version
    )


async def _saved_version(ref: FrameRef) -> Read | ToolRefusal:
    try:
        version = await derived_apis_holder.get().client.read_saved_frame(ref)
    except LiveApisNotConfigured as exc:
        return ToolRefusal.upstream_error(
            upstream_code=None, detail=str(exc), retry_after_s=None, service_failure=True
        )
    except ApisCallError as exc:
        if (exc.status, exc.code) == (404, "version_unknown"):
            refused = ToolRefusal.frame_not_held(
                spec_id=ref.spec_id, content_version=ref.content_version
            )
            return replace(refused, upstream_code=exc.code)
        return refusal_of_failure(exc)
    return SavedRead(version)


async def _v2_dataset(spec_id: str) -> Mapping[str, Any] | ToolRefusal:
    """Read the exact route 6 dataset for a bare id, following an alias once."""
    client = runner_holder.get()
    answer = await client.get(_V2_DATASET_PATH.format(dataset_id=segment(spec_id)))
    if isinstance(answer, ToolRefusal):
        return answer
    if answer.status_code != HTTPStatus.PERMANENT_REDIRECT:
        return _dataset_answer(spec_id, answer)
    target = redirected_dataset(answer.request.url, answer.headers.get("location"), spec_id)
    if target is None:
        return refusal_of_failure(invalid(answer, "dataset redirect"))
    answer = await client.get(_V2_DATASET_PATH.format(dataset_id=target))
    if not isinstance(answer, ToolRefusal) and answer.is_redirect:
        answer = refusal_of_failure(invalid(answer, "dataset redirect"))
    return answer if isinstance(answer, ToolRefusal) else _dataset_answer(target, answer)


def _dataset_answer(spec_id: str, answer: httpx2.Response) -> Mapping[str, Any] | ToolRefusal:
    """Parse a route 6 result or give its refusal."""
    status = answer.status_code
    if status == HTTPStatus.OK:
        try:
            dataset = stored_dataset(answer)
            if dataset["id"] != spec_id or OPS_ID.fullmatch(spec_id):
                raise invalid(answer, "dataset")
            return dataset
        except ApisCallError as unusable:
            document = problem_json(answer) or {}
            if (
                document.get("id") == spec_id
                and spec_id.startswith("spec_")
                and document.get("kind") == "base"
                and "latest_version" in document
                and document["latest_version"] is None
                and "definition" not in document
                and document.get("links") == {"versions": f"/v2/datasets/{spec_id}/versions"}
            ):
                return ToolRefusal.bare_frames_lost(spec_ids=(spec_id,), expired=False)
            return refusal_of_failure(unusable)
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
    if code == "dataset_not_carried_over":
        return ToolRefusal.bare_frames_lost(spec_ids=(spec_id,), expired=False)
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
