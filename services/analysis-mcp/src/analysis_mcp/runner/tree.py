"""The request trees dfo-apis' analysis runner computes a tool call from.

A verb call becomes a one-node tree (`verb_tree`) shaped `{verb, arguments, inputs}`.
The `arguments` are the op-spec's parameters but its frame slots, and
`inputs` names the frames `data` and, for the second frame of a two-sided verb,
`other`. They fill the runner's slots as `_SECOND_SLOT` names them:
`right_frame_ref` for `sum_of` and `join`, `denominator_frame_ref` for `share_of`
and `quotient_of`. `compare` computes `data` minus `other`, the right side minus
the left, so its `right_frame_ref` is `data` and its `frame_ref` is `other`. A
two-sided call with no second frame sends `data` alone, and the runner reads it
on both sides.

A frame ref becomes a root node (`root_node`). An `ops_` pair is a frame the
runner stored, `{spec_id, content_version}`, which it computes again from its
stored recipe. A `spec_` pair is a frame `get_data` registered in the
materialisation store, whose mint record (`common.materialisation.records.mint_record.MintRecord`)
names the dataset version apis holds and the options it was read with. A pair the
store holds no record for takes the record dfo-apis names for it
(`common.materialisation.records.record_verdict.frame_verdict`). Its root
is that version with the rendering the options state: `without_party_totals`,
`columns`, the record's enrichment columns sorted and each listed once, `[]` when
the frame has none, and `groupby`, its `by` sorted, when the frame was fetched with a
`breakdown` or a `stat_vars` sum, which the dataset of the mint record is already summed
for. These are the spellings a stored recipe's root names
(`common.materialisation.rendering.root_rendering`). On a public call
(`default_enrichment`), a record of the plain rendering sends no `columns`, so the root
takes what a Spec root takes. A record that names the file its frame was read from
(`MintRecord.artifact_digest`) puts that digest on the root as `artifact_digest`, which
pins the file: dfo-apis reads that file or refuses `artifact_expired`, so a file a later
render linked in its place never answers for the frame. A record of the version's own
frame names no file and its root pins none. A `spec_` pair neither the store nor dfo-apis names is
sent as a version read with no columns, and an INFO line names the pair, unless it is
a frame of a dfo-apis `/v2` dataset version, held in the store or served by dfo-apis
(`RecordVerdict.version`, `common.materialisation.stores.holder.frame_mint_record`),
since the runner reads version 1 frames alone. `v2_frames` finds the calls that read
those, which are computed as derived datasets (`analysis_mcp.derive.run`), and refuses a
call that reads a frame of each kind. An anchor over one refuses
`derived_dataset_unavailable`. A canonical frame's pair is its own dataset version, and
dfo-apis refuses any other pair it does not hold, which the runner client reads as the frame not held. Every other verdict of the
record read (`common.materialisation.records.record_verdict.Verdict`) refuses as `_refused` says: a record that
does not decode `frame_integrity_failed`, a frame whose file dfo-apis does not serve
`frame_expired` saying `get_data` returns a new frame_ref (`ToolRefusal.frame_file_gone`),
which, read for a rebuild, also says the server could not rebuild it, a dataset version
dfo-apis took down `snapshot_revoked` (`ToolRefusal.frame_revoked`), and a failed read of
the store or of dfo-apis `service_unavailable`, which a retry may mend. The runner reads
a root with no other option, so a frame fetched with one refuses `rendering_not_recorded`.

A Spec root (`spec_root`) is the Spec alone, `{spec_id}`, which the runner reads
at its newest version. With no `rendering` it takes the enrichment columns the
dataset's roles need (dfo-apis `analysis_roots.enrichment_columns`), the columns
the public `get_data` adds, so its root record, and the `ops_` id of a call over
it, are those of the same call over the frame `get_data` returns. A bare
`spec_id` argument that names a dfo-apis `/v2` dataset is read by the derive
(`v2_frames`); any other is held in the op-spec as `newest_ref`, a pair naming no
version, and `verb_tree` sends its Spec root in its place (`replaced`). A frame
fetched again after the runner lost it is the Spec root of the rendering its mint
record states, pinning no file, since the newest version may link another. A frame
neither the store nor dfo-apis names refuses `frame_not_held`,
saying the server could not rebuild it, since a Spec root of another rendering holds
other rows, and any other verdict refuses as for a root. A call reads each pair's lookup once
(`common.materialisation.records.record_verdict.lookups_for_call`, opened by `analysis_mcp.runner.pipeline.run_on_runner`), so
this rebuild reads the verdict the root read.

The runner names the frame a Spec root read only in the stored recipe's root
records, each the shape of a mint record: the frame pair, the dataset version and
the options. `record_spec_reads` reads them from the result's manifest and puts
each in the store as the mint record `get_data` would write for that frame, so a
later call naming the frame pair reads the same root as the call that named it.

`place_level` puts a `filter` step keeping the places at that level under the
verb, on each input, so the call computes the tree an explicit `filter` call and
the verb over its result would, and gets its ids. The step's predicate reads the
`{role}_type` column of the first typed role (`dfo_analysis_engine.vocabulary.place_type.TYPED_ROLES`)
the side keys by (`_place_role`), a rank's `partition_by` after its `rank_by`
(`_side_keys`), else of `observationAbout`, the one place role
whose mixed levels refuse `place_levels_mixed`. A frame without that column
refuses `role_ambiguous` on `predicates`, a parameter the caller did not send, so
`verbs` rewrites that refusal for the columns `place_level_columns` names.

The runner checks every rolling literal against the latest period it finds
itself, so no tree carries `anchor_key`. The key names the anchor record
`resolve_anchor` stored, whose `roots` are the frames the anchor route was asked
about. A rolling call sends them as the request's `anchor_roots`
(`analysis_mcp.runner.client.Anchor`), each the root node `root_node` gives, so the runner
takes the latest period over the roots the literals were written from, such as
both sides of a pairing whose one side the call grows. The anchor roots stay
apart from the frames the call passed (`Tree.refs_by_root`), so a refusal over
one of them names the record. A key that names no readable record, a record
naming a derived (`ops_`) root, and a call whose `rolling.population` is not
the record's populations refuse `rolling_anchor_unresolved` before any call. The
answer is checked to have read no root outside the record (`analysis_mcp.runner.client`).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any

from common.apis.derived_replay import DEFAULT_RETRY_AFTER_S, problem_json, retry_after_s
from common.apis.errors import ApisCallError
from common.apis.parsers import segment, stored_dataset, text
from common.apis.v2_problem import read_v2_problem
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.anchor_record import AnchorRecordIntegrityError
from common.materialisation.records.mint_record import MintRecord, read_mint_record
from common.materialisation.records.record_verdict import RecordVerdict, Verdict, frame_verdict
from common.materialisation.rendering import root_rendering, write_mint_record
from common.materialisation.stores.holder import get_store
from common.mcp.allowance import ALLOWANCE_EXHAUSTED, allowance_named
from common.mcp.refusal import relayed_problem
from dfo_analysis_engine.vocabulary.place_type import (
    PLACE_ROLE,
    TYPED_ROLES,
    PlaceLevel,
    type_column,
)
from pydantic import ValidationError

from analysis_mcp.derive.refusals import refusal_of_failure
from analysis_mcp.derive.run import Read
from analysis_mcp.derive.sources import together
from analysis_mcp.errors.refusal import ToolRefusal
from analysis_mcp.opspec.identity import OpSpecVariant
from analysis_mcp.opspec.models import AggregateOpSpec, FilterOpSpec, RankOpSpec
from analysis_mcp.opspec.types import PlaceLevelPredicate, Populations, Verb
from analysis_mcp.runner.client import Anchor, Pair, Pin, RefsByPin, node_pin
from analysis_mcp.runner.derived import DerivedUnread, read_derived_manifest, runner_holder

logger = logging.getLogger(__name__)

# The op-spec field holding each two-sided verb's second frame.
_SECOND_SLOT: Mapping[Verb, str] = {
    Verb.COMPARE: "right_frame_ref",
    Verb.SUM_OF: "right_frame_ref",
    Verb.JOIN: "right_frame_ref",
    Verb.SHARE_OF: "denominator_frame_ref",
    Verb.QUOTIENT_OF: "denominator_frame_ref",
}

# The op-spec frame slots, which the tree's `inputs` fill in place of `arguments`.
_FRAME_SLOTS = frozenset({"verb", "frame_ref", *_SECOND_SLOT.values()})

# Arguments a tree states only when set: a call that leaves them at their default sends
# the tree without them, and the runner reads the default.
_SENT_WHEN_SET: Mapping[str, object] = {
    "partition_by": (),
    "allow_sparse_breakdowns": False,
    "on": {},
}

# The content_version a bare `spec_id` argument is held under until the runner reads
# the Spec (`newest_ref`). It names no version: `verb_tree` sends the Spec root in
# its place, so it reaches no request.
_NEWEST = "cv_" + "0" * 32


def newest_ref(spec_id: str) -> FrameRef:
    """The pair a bare `spec_id` argument is held under in an op-spec."""
    return FrameRef(spec_id=spec_id, content_version=_NEWEST)


@dataclass(frozen=True, kw_only=True)
class Tree:
    """A request tree, the caller's frame refs each of its roots stands for, by the
    pair the root names (the runner's refusals name a root by that pair) and, for a
    root that pins its file, by its pin as well (a pinned root's refusal names the pin),
    a rolling call's anchor record, and the Specs sent as Spec roots, which name no
    pair."""

    node: dict[str, Any]
    refs_by_root: Mapping[Pair, tuple[FrameRef, ...]]
    refs_by_pin: RefsByPin = field(default_factory=dict)
    anchor: Anchor | None = None
    spec_roots: frozenset[str] = frozenset()


def _refused(ref: FrameRef, read: RecordVerdict, *, rebuilding: bool) -> ToolRefusal | None:
    """The refusal every reader of the `spec_` frame `ref` gives for the verdict `read`
    (`common.materialisation.records.record_verdict.verdict_of`), `None` for `READ` and `SEND_AS_GIVEN`, which
    each reader answers on its own. `rebuilding` is a read for the rebuild of a lost
    frame (`spec_root`), whose refusal says the server could not rebuild it. The one place
    this module turns a verdict into a refusal."""
    spec_id, content_version = ref.spec_id, ref.content_version
    match read.verdict:
        case Verdict.READ | Verdict.SEND_AS_GIVEN:
            return None
        case Verdict.UNKNOWN_RENDERING:
            return ToolRefusal.rendering_not_recorded(
                spec_id=spec_id, content_version=content_version, options=read.options
            )
        case Verdict.UNDECODABLE:
            # A record that does not decode reads the same on every retry.
            return ToolRefusal.frame_integrity_failed(
                spec_id=spec_id, content_version=content_version, reason=read.reason or ""
            )
        case Verdict.RETRY:
            return ToolRefusal.frame_store_unavailable(
                spec_id=spec_id,
                content_version=content_version,
                retry_after_s=DEFAULT_RETRY_AFTER_S,
                service=read.service or "frame-store",
            )
        case Verdict.GONE:
            gone = ToolRefusal.frame_file_gone(spec_id=spec_id, content_version=content_version)
            return gone.not_rebuilt() if rebuilding else gone
        case Verdict.REVOKED:
            return ToolRefusal.frame_revoked(spec_id=spec_id, content_version=content_version)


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

    versions: Mapping[Pair, Read]


async def v2_frames(
    op_spec: OpSpecVariant,
    *,
    newest: Collection[str],
    results: Collection[FrameRef] = (),
) -> V2Frames | ToolRefusal | None:
    """The `/v2` frames `op_spec` reads, those of `results` aside, which other verbs of the
    same calculation give, `None` for a call over version 1 frames alone, which
    the runner computes, or a refusal: one frame of each kind, which no service computes
    over, or a bare id of `newest` that could not be placed."""
    refs = {
        (ref.spec_id, ref.content_version): ref
        for _, ref in op_spec
        if isinstance(ref, FrameRef) and ref not in results
    }
    placed = await together(_placed(ref, newest=newest) for ref in refs.values())
    versions: dict[Pair, Read] = {}
    older: list[FrameRef] = []
    unread: ToolRefusal | None = None
    for (pair, ref), (read, refusal) in zip(refs.items(), placed, strict=True):
        bare = _bare(ref, newest)
        if bare and refusal is not None:
            return refusal
        unread = unread or refusal
        if read is None:
            older.append(ref)
        else:
            versions[pair] = read
    if versions and older:
        # A frame whose record could not be read is not known to be of the earlier kind.
        return unread or ToolRefusal.frames_of_two_kinds(
            spec_id=older[0].spec_id, bare=older[0].spec_id in newest
        )
    return V2Frames(versions=versions) if versions else None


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
        read = await frame_verdict(ref.spec_id, ref.content_version, logger=logger)
        return read.version, _refused(ref, read, rebuilding=False)
    return None, None


async def _v2_dataset(spec_id: str) -> Mapping[str, Any] | ToolRefusal | None:
    """The dfo-apis `/v2` dataset a bare `spec_id` argument names
    (`_V2_DATASET_PATH`). It names none, `None`, only when route 6 says so
    (`_NOT_A_V2_DATASET`, or a 308 to the dataset an identity version 1 id maps to), and then
    goes to the runner as a Spec root.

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
    if (status, code) in _NOT_A_V2_DATASET:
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


async def root_node(
    ref: FrameRef, *, default_enrichment: bool = False
) -> tuple[dict[str, Any], Pair] | ToolRefusal:
    """The root node of `ref` and the pair it names, or the refusal for a frame the
    runner cannot read. See the module docstring."""
    derived = ref.spec_id.startswith("ops_")
    if not ref.content_version.startswith("ocv_" if derived else "cv_"):
        return ToolRefusal.frame_not_held(spec_id=ref.spec_id, content_version=ref.content_version)
    if derived:
        return ref.model_dump(), (ref.spec_id, ref.content_version)
    read = await frame_verdict(ref.spec_id, ref.content_version, logger=logger)
    if (refusal := _refused(ref, read, rebuilding=False)) is not None:
        return refusal
    record = read.record
    if record is None:
        if read.version is not None:
            return ToolRefusal.derived_dataset_unavailable(
                spec_id=ref.spec_id, content_version=ref.content_version
            )
        logger.info(
            "no mint record for %s/%s; sending the frame pair as its dataset version",
            ref.spec_id,
            ref.content_version,
        )
        node = {**ref.model_dump(), "rendering": {"without_party_totals": False, "columns": []}}
        return node, (ref.spec_id, ref.content_version)
    dataset = record.dataset
    rendering = root_rendering(record, default_enrichment=default_enrichment)
    node = {**dataset.model_dump(), "rendering": rendering}
    if record.artifact_digest is not None:
        node["artifact_digest"] = record.artifact_digest
    return node, (dataset.spec_id, dataset.content_version)


async def spec_root(
    ref: FrameRef, *, default_enrichment: bool = False
) -> dict[str, Any] | ToolRefusal:
    """The Spec root that fetches the `spec_` frame `ref` again at its newest version,
    with the rendering its mint record states, or the refusal for a frame whose
    rendering cannot be established. See the module docstring."""
    read = await frame_verdict(ref.spec_id, ref.content_version, logger=logger)
    if (refusal := _refused(ref, read, rebuilding=True)) is not None:
        return refusal
    if read.record is None:
        # Neither the store nor dfo-apis names the pair (`Verdict.SEND_AS_GIVEN`): it is
        # held nowhere, and a Spec root of another rendering holds other rows.
        return ToolRefusal.frame_not_held(
            spec_id=ref.spec_id, content_version=ref.content_version
        ).not_rebuilt()
    rendering = root_rendering(read.record, default_enrichment=default_enrichment)
    return {"spec_id": ref.spec_id, "rendering": rendering}


def _recipe_slots(step: Mapping[str, Any]) -> dict[str, str]:
    """The op-spec slot a stored recipe keeps each input of the request node `step`
    under, the mirror of `_sides`."""
    second = _SECOND_SLOT.get(step["verb"])
    if second is None or "other" not in step["inputs"]:
        return {"data": "frame_ref"}
    if step["verb"] == Verb.COMPARE:
        return {"data": second, "other": "frame_ref"}
    return {"data": "frame_ref", "other": second}


def _spec_roots_read(
    sent: Mapping[str, Any], stored: Mapping[str, Any], roots: Sequence[object]
) -> Iterator[tuple[str, object]]:
    """Each Spec root of the request tree `sent` with the record dfo-apis keeps for it,
    read at the same place in the stored recipe's tree `stored`, since a record names
    the served id, which can differ from the id sent. A stored node is `{"root": index}`
    or holds `inputs` by op-spec slot (`_recipe_slots`)."""
    match stored:
        case {"root": int(index)} if "content_version" not in sent and index < len(roots):
            yield sent["spec_id"], roots[index]
        case {"inputs": Mapping() as inputs} if "inputs" in sent:
            for name, slot in _recipe_slots(sent).items():
                if slot in inputs:
                    yield from _spec_roots_read(sent["inputs"][name], inputs[slot], roots)


async def record_spec_reads(
    result: FrameRef, tree: Mapping[str, Any]
) -> dict[str, tuple[FrameRef, ...]]:
    """The frames the runner read for the Spec roots of the request `tree` to compute
    `result`, each put in the store as its mint record, by the id sent. A frame whose
    manifest or record cannot be read, or whose record is not stored, is left out, so
    the caller is named no pair a later call cannot read again. A record of a `/v2`
    version's frame is never stored (`write_mint_record`). The writes run together,
    each under `write_mint_record`'s bounds, since the answer already exists."""
    try:
        manifest = await read_derived_manifest(result)
    except DerivedUnread as exc:
        logger.warning("manifest of %s unread; Spec reads not recorded: %s", result.spec_id, exc)
        return {}
    recipe = manifest.get("recipe")
    stored = recipe.get("tree") if isinstance(recipe, Mapping) else None
    roots = recipe.get("roots") if isinstance(recipe, Mapping) else None
    if not isinstance(stored, Mapping) or not isinstance(roots, list):
        logger.warning("recipe of %s holds no tree; Spec reads not recorded", result.spec_id)
        return {}
    records: dict[Pair, MintRecord] = {}
    sent_as: dict[Pair, str] = {}
    for spec_id, root in _spec_roots_read(tree, stored, roots):
        try:
            record = read_mint_record(root)
        except ValidationError as exc:
            logger.warning("record of %s in %s skipped: %s", spec_id, result.spec_id, exc)
            continue
        pair = (record.frame.spec_id, record.frame.content_version)
        records.setdefault(pair, record)
        sent_as.setdefault(pair, spec_id)
    written = await asyncio.gather(
        *(write_mint_record(record, logger=logger) for record in records.values())
    )
    read: dict[str, tuple[FrameRef, ...]] = {}
    for (pair, record), stored_record in zip(records.items(), written, strict=True):
        if stored_record:
            spec_id = sent_as[pair]
            read[spec_id] = (*read.get(spec_id, ()), record.frame)
    return read


def _sides(op_spec: OpSpecVariant) -> tuple[FrameRef, FrameRef | None]:
    """The frames of `op_spec` that fill `data` and `other`."""
    slot = _SECOND_SLOT.get(op_spec.verb)
    second: FrameRef | None = None if slot is None else getattr(op_spec, slot)
    if second is None:
        return op_spec.frame_ref, None
    if op_spec.verb is Verb.COMPARE:
        return second, op_spec.frame_ref
    return op_spec.frame_ref, second


async def _anchor(anchor_key: str, *, populations: Populations) -> Anchor | ToolRefusal:
    """The anchor record under `anchor_key` as a rolling call over `populations`
    sends it, or the refusal for a record the call cannot be sent with."""
    try:
        record = await get_store().get_anchor_record(anchor_key)
    except AnchorRecordIntegrityError as exc:
        return ToolRefusal.rolling_anchor_unresolved(
            detail="anchor_record_unreadable", reason=exc.reason, context={"anchor_key": anchor_key}
        )
    if record is None:
        return ToolRefusal.rolling_anchor_unresolved(
            detail="anchor_record_missing",
            reason=f"no record is stored under {anchor_key}",
            context={"anchor_key": anchor_key},
        )
    stated = [population.model_dump(mode="json") for population in populations]
    if stated != [population.model_dump(mode="json") for population in record.populations]:
        return ToolRefusal.rolling_anchor_unresolved(
            detail="populations_differ",
            reason=f"rolling.population is not the populations {anchor_key} was resolved over",
            context={"anchor_key": anchor_key},
        )
    nodes: list[dict[str, Any]] = []
    pairs: set[Pair] = set()
    for ref in record.roots:
        if ref.spec_id.startswith("ops_"):
            # The runner takes a latest period over dataset roots only, and
            # `resolve_anchor` stores no record over a derived one.
            return ToolRefusal.rolling_anchor_unresolved(
                detail="anchor_record_unreadable",
                reason=f"the record under {anchor_key} names the derived frame {ref.spec_id}",
                context={"anchor_key": anchor_key},
            )
        root = await root_node(ref)
        if isinstance(root, ToolRefusal):
            return root
        node, pair = root
        nodes.append(node)
        pairs.add(pair)
    return Anchor(key=anchor_key, nodes=tuple(nodes), pairs=frozenset(pairs))


def _place_role(keys: tuple[str, ...]) -> str:
    """The role whose places a `place_level` step keeps on a side keyed by `keys`."""
    return next((key for key in keys if key in TYPED_ROLES), PLACE_ROLE)


def _side_keys(op_spec: OpSpecVariant) -> tuple[tuple[str, ...], tuple[str, ...]]:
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
    return frozenset(type_column(_place_role(keys)) for keys in _side_keys(op_spec))


def _level_step(
    node: dict[str, Any], ref: FrameRef, *, level: PlaceLevel, keys: tuple[str, ...]
) -> dict[str, Any]:
    """`node` under the `filter` step an explicit `filter` call keeping the places at
    `level` sends, its arguments built as `verb_tree` builds every verb's."""
    predicate = PlaceLevelPredicate(column=type_column(_place_role(keys)), level=level)
    step = FilterOpSpec(frame_ref=ref, predicates=(predicate,))
    arguments = step.model_dump(mode="json", exclude=set(_FRAME_SLOTS), exclude_none=True)
    return {"verb": str(Verb.FILTER), "arguments": arguments, "inputs": {"data": node}}


def _arguments(op_spec: OpSpecVariant) -> dict[str, Any]:
    """The tree `arguments` of `op_spec`: its parameters but its frame slots, `None`
    ones and those `_SENT_WHEN_SET` names at their default left out."""
    dumped = op_spec.model_dump(mode="json", exclude=set(_FRAME_SLOTS), exclude_none=True)
    return {
        name: value
        for name, value in dumped.items()
        if not (name in _SENT_WHEN_SET and getattr(op_spec, name) == _SENT_WHEN_SET[name])
    }


async def verb_tree(
    op_spec: OpSpecVariant,
    *,
    anchor_key: str | None = None,
    place_level: PlaceLevel | None = None,
    replaced: Mapping[Pair, dict[str, Any]] | None = None,
    default_enrichment: bool = False,
) -> Tree | ToolRefusal:
    """The one-node tree of `op_spec`, with the anchor roots of the record under
    `anchor_key` when given, or the refusal for a frame it reads. A frame ref whose
    pair is in `replaced` is sent as the root node it maps to, `place_level`
    filters each input to that level first, and `default_enrichment` is a public
    call's reading of a plain record (see the module docstring)."""
    arguments = _arguments(op_spec)
    inputs: dict[str, Any] = {}
    refs_by_root: dict[Pair, tuple[FrameRef, ...]] = {}
    refs_by_pin: dict[Pin, tuple[FrameRef, ...]] = {}
    spec_roots: set[str] = set()
    data, other = _sides(op_spec)
    keys = dict(zip(("data", "other"), _side_keys(op_spec), strict=True))
    for name, ref in (("data", data), ("other", other)):
        if ref is None:
            continue
        if replaced is not None and (ref.spec_id, ref.content_version) in replaced:
            node = replaced[ref.spec_id, ref.content_version]
            pair: Pair | None = (
                (node["spec_id"], node["content_version"]) if "content_version" in node else None
            )
        else:
            root = await root_node(ref, default_enrichment=default_enrichment)
            if isinstance(root, ToolRefusal):
                return root
            node, pair = root
        inputs[name] = (
            node
            if place_level is None
            else _level_step(node, ref, level=place_level, keys=keys[name])
        )
        # A Spec root names no pair: the runner names the version it read.
        if pair is None:
            spec_roots.add(node["spec_id"])
        else:
            held = refs_by_root.get(pair, ())
            refs_by_root[pair] = held if ref in held else (*held, ref)
        if (pin := node_pin(node)) is not None:
            held = refs_by_pin.get(pin, ())
            refs_by_pin[pin] = held if ref in held else (*held, ref)
    anchor: Anchor | None = None
    # `op_spec.with_anchor_key` gives a key to every rolling call and to no other.
    rolling = getattr(op_spec, "rolling", None)
    if anchor_key is not None and rolling is not None:
        anchored = await _anchor(anchor_key, populations=rolling.population)
        if isinstance(anchored, ToolRefusal):
            return anchored
        anchor = anchored
    node = {"verb": str(op_spec.verb), "arguments": arguments, "inputs": inputs}
    return Tree(
        node=node,
        refs_by_root=refs_by_root,
        refs_by_pin=refs_by_pin,
        anchor=anchor,
        spec_roots=frozenset(spec_roots),
    )
