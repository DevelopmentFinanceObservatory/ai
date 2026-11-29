"""Stores in apis the recipe of every derived frame the materialisation store
holds. Run as `python -m harness.recipe_backfill`.

A derived frame published to apis carries its recipe (`common.recipe`) with
the publish. A frame published before that was the case has its recipe only in the
materialisation bucket, in its own trace and its ancestors' traces. This job
rebuilds each recipe from the bucket and writes it through
`PUT /api/datasets/frames/{spec_id}/{content_version}/recipe`, so the frame can be
replayed after the bucket's objects are deleted.

The walk is `MaterialisationStore.list_frames`, oldest first, keeping the derived
(`ops_`) frames. For each one:

1. `common.recipe.build_recipe` reads the frame's trace and every derived
   ancestor's, and each root's mint record. A root with no record gets one from
   `data_mcp.mint_recovery.recover_mint_record` over apis' versions route. A
   frame with a missing ancestor, an unreadable trace or an unrecoverable root has
   no recipe built, and nothing partial is sent. apis is asked whether it
   already holds a recipe for it.
2. With `--write`, the recipe is put to apis, which stores it, answers that
   the pair already holds it, refuses it as a conflict, or answers that the pair
   was never published. Without `--write` the job reads the stored recipe and
   compares the two hashes, and writes nothing to apis or to the store.

A recovered mint record is kept for the rest of the run, and with `--write` it is
written to the store, so later frames and later runs read it.

Every frame ends with one `Reason`. The report lists each frame with its reason
and closes with the counts an operator reads before restoring the bucket's age
rule. A run is safe to repeat: apis keeps a pair's first recipe, so a second
`--write` run finds every stored recipe already held.

The job reads traces and mint records. `get_trace` on the bucket-backed store
downloads the frame's whole object, at most its 64 MiB encoded-bytes ceiling,
checks its digest and reads the trace from the Parquet footer. No column is
decoded, so no rows are claimed from the frame row budget. Each derived frame's
trace is kept for the run once read, so an ancestor is downloaded once however
many frames were built on it. `FRAMES_IN_FLIGHT` frames are processed at a time.
A root with no mint record is the one frame decoded: recovery reads it in full to
count its StatVars, under the store's row ceiling, one root at a time and once per
run. The job writes no frame object and deletes nothing.

`--count-unserved` and `--publish-unserved` ask the other question a legacy
frame raises: whether apis serves it. A chart reads a derived frame's rows from
apis (`harness.derived_frames`), through the derived manifest route
`GET /api/datasets/derived/{spec_id}/{content_version}` and its `/file`, so a
derived frame only the bucket holds charts no rows. `--count-unserved` reads that
manifest for every derived frame and writes nothing. `--publish-unserved`
publishes each frame apis answers `snapshot_not_found` or `artifact_expired` for
through the publish door (`presentation_mcp.client.PlatformAssembler.publish_frame`)
with its recipe, one frame at a time, and reads the manifest again. A matching
repeat publish links the frame again, so a frame past apis' retention is served
again. A frame apis took down (`snapshot_revoked`) is reported and left alone.

Settings come from the environment or `.env`, under the names the services use:
`DFO_APIS_URL`, `DATASETS_FIRST_PARTY_PRINCIPAL` and `FRAME_STORE_BUCKET`.

Exit status: 0 when every frame reached a settled reason, 1 when a frame ended
`apis_failure` or `unexpected_error` and a rerun may settle it, 2 when a setting
is missing or apis refused the first call. The serving modes exit 0 when no
frame is left unserved or unreadable, and 1 otherwise.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any

# Registers the codec a derived frame's stored trace decodes through.
import analysis_mcp.trace  # noqa: F401
from common.apis_auth import apis_auth_provider
from common.live_apis import PUBLISH_CONFLICT, LiveApisClient, LiveApisError
from common.materialisation import (
    AnchorRecord,
    FrameListing,
    FrameRef,
    MaterialisationStore,
    MintRecord,
    MintRecordUnrecoverableError,
    StoredFrameTrace,
    build_store,
    set_store,
)
from common.recipe import (
    RecipeAncestorMissingError,
    RecipeAnchorError,
    RecipeRootUnrecoverableError,
    RecipeTraceUnusableError,
    build_recipe,
)
from data_mcp.mint_recovery import recover_mint_record
from presentation_mcp.client import PlatformAssembler
from presentation_mcp.platform_contract import NormalFormConflict, Refusal
from presentation_mcp.settings import Settings as PresentationSettings
from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from common.materialisation import HeldFrame
    from dfo_frame_grammar import Frame

    from harness.recipe_replay import PublishFrame

logger = logging.getLogger(__name__)

# Frames processed at once. Each holds at most one downloaded frame object, so
# this bounds the job's memory at four times the store's encoded-bytes ceiling.
FRAMES_IN_FLIGHT = 4

_DERIVED_SPEC_ID_PREFIX = "ops_"
_SNAPSHOT_NOT_FOUND = "snapshot_not_found"
_HASH_CONFLICT = "recipe_requires_matching_normal_form_hash"
_REPLAY_KEY_CONFLICT = "recipe_requires_matching_replay_key"

# The manifest refusals of a pair a publish can make apis serve: one it never
# stored, and one whose stored frame is gone.
_UNSERVED_CODES = frozenset({_SNAPSHOT_NOT_FOUND, "artifact_expired"})
_SNAPSHOT_REVOKED = "snapshot_revoked"

# A derived pair no frame has. apis answers a read of its recipe `recipe_not_found`
# after checking the principal, so the read tests the URL and the principal and
# nothing else.
_PREFLIGHT_FRAME = FrameRef(spec_id="ops_" + "0" * 32, content_version="ocv_" + "0" * 32)


class Reason(StrEnum):
    """How one derived frame ended."""

    STORED = "stored"
    ALREADY_STORED = "already_stored"
    WOULD_STORE = "would_store"
    NOT_PUBLISHED = "not_published"
    MISSING_ANCESTOR = "missing_ancestor"
    ROOT_UNRECOVERABLE = "root_unrecoverable"
    TRACE_UNUSABLE = "trace_unusable"
    ANCHOR_UNRESOLVED = "anchor_unresolved"
    CONFLICT = "conflict"
    APIS_FAILURE = "apis_failure"
    UNEXPECTED_ERROR = "unexpected_error"


# apis holds a recipe for the frame.
_HELD = (Reason.STORED, Reason.ALREADY_STORED)
# A rerun may end the frame differently.
_UNSETTLED = (Reason.APIS_FAILURE, Reason.UNEXPECTED_ERROR)
# No recipe could be built, so apis was not asked whether the frame is published.
_UNBUILT = (
    Reason.MISSING_ANCESTOR,
    Reason.ROOT_UNRECOVERABLE,
    Reason.TRACE_UNUSABLE,
    Reason.ANCHOR_UNRESOLVED,
)


@dataclass(frozen=True, kw_only=True)
class FrameOutcome:
    """One derived frame's result. `detail` names what `reason` leaves open: the
    missing pair, the root and why it is unrecoverable, a conflict's constraint id,
    or a failed call's status and code."""

    ref: FrameRef
    created_at: datetime
    reason: Reason
    detail: str | None = None


@dataclass(frozen=True, kw_only=True)
class BackfillReport:
    """What one run found. `outcomes` is in walk order, oldest frame first."""

    write: bool
    at: datetime
    frames_held: int
    derived_held: int
    oldest_created_at: datetime | None
    outcomes: tuple[FrameOutcome, ...]

    def counts(self) -> Counter[Reason]:
        return Counter(outcome.reason for outcome in self.outcomes)

    @property
    def settled(self) -> bool:
        """Whether no frame ended on a failure a rerun may clear."""
        return not any(outcome.reason in _UNSETTLED for outcome in self.outcomes)

    def render(self) -> str:
        """The report as text: a line per frame, then the counts."""
        counts = self.counts()
        held = sum(counts[reason] for reason in _HELD)
        ready = counts[Reason.WOULD_STORE]
        unbuilt = sum(counts[reason] for reason in _UNBUILT)
        without = len(self.outcomes) - held - ready - counts[Reason.NOT_PUBLISHED]
        lines = [
            f"Recipe backfill, {'write' if self.write else 'dry run'}, {_stamp(self.at)}",
            f"Frames held: {self.frames_held}, of which derived: {self.derived_held}",
            f"Derived frames in this run: {len(self.outcomes)}",
            "",
            *(_frame_line(outcome) for outcome in self.outcomes),
            "",
            "Outcomes",
            *(f"  {reason.value:<19}{counts[reason]}" for reason in Reason if counts[reason]),
            "",
            f"Derived frames with a recipe stored in dfo-apis: {held}"
            f" (stored {counts[Reason.STORED]},"
            f" already stored {counts[Reason.ALREADY_STORED]})",
        ]
        if not self.write:
            lines.append(
                f"Recipes built and held back by the dry run: {ready}"
                " (--write stores each one whose frame is published)"
            )
        lines.append(f"Derived frames without a stored recipe: {without}")
        lines.extend(
            f"  {reason.value:<19}{counts[reason]}"
            for reason in Reason
            if counts[reason] and reason not in (*_HELD, Reason.WOULD_STORE, Reason.NOT_PUBLISHED)
        )
        if unbuilt:
            lines.append(
                f"  ({unbuilt} of these had no recipe to send, so dfo-apis was not asked"
                " whether they are published)"
            )
        if self.write:
            lines.append(
                f"Not published in dfo-apis, so no card draws on them:"
                f" {counts[Reason.NOT_PUBLISHED]}"
            )
        lines.append(self._oldest_line())
        return "\n".join(lines)

    def _oldest_line(self) -> str:
        if self.oldest_created_at is None:
            return "Oldest frame object: none held"
        age = self.at - self.oldest_created_at
        return (
            f"Oldest frame object: {age.total_seconds() / 86_400:.1f} days"
            f" (written {_stamp(self.oldest_created_at)})"
        )


def _stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pair(ref: FrameRef) -> str:
    return f"{ref.spec_id} {ref.content_version}"


def _frame_line(outcome: FrameOutcome) -> str:
    line = f"{outcome.reason.value:<19}{_pair(outcome.ref)} {_stamp(outcome.created_at)}"
    return line if outcome.detail is None else f"{line} {outcome.detail}"


class _RunStore:
    """The store as one run reads it: a `MaterialisationStore` that keeps each derived
    frame's trace once read, and each recovered mint record. `recover` is the
    `build_recipe` recovery routine. Only with `write` does a recovered record reach
    the store underneath."""

    def __init__(self, store: MaterialisationStore, *, client: LiveApisClient, write: bool) -> None:
        self._store = store
        self._client = client
        self._write = write
        self._traces: dict[tuple[str, str], StoredFrameTrace] = {}
        self._recovered: dict[tuple[str, str], MintRecord] = {}
        self._unrecoverable: dict[tuple[str, str], MintRecordUnrecoverableError] = {}
        # One recovery at a time, so frames in flight over one root share its answer.
        self._recovering = asyncio.Lock()

    async def recover(self, ref: FrameRef) -> MintRecord:
        key = (ref.spec_id, ref.content_version)
        async with self._recovering:
            if key in self._recovered:
                return self._recovered[key]
            if key in self._unrecoverable:
                raise self._unrecoverable[key]
            try:
                record = await recover_mint_record(
                    ref, dataset_versions=self._client.list_versions, store=self._store
                )
            except MintRecordUnrecoverableError as exc:
                self._unrecoverable[key] = exc
                raise
            if self._write:
                await self._store.put_mint_record(record)
            self._recovered[key] = record
            return record

    async def get_trace(self, ref: FrameRef) -> StoredFrameTrace | None:
        key = (ref.spec_id, ref.content_version)
        if key not in self._traces:
            trace = await self._store.get_trace(ref)
            if trace is None:
                return None
            self._traces[key] = trace
        return self._traces[key]

    async def get_mint_record(self, ref: FrameRef) -> MintRecord | None:
        recovered = self._recovered.get((ref.spec_id, ref.content_version))
        return recovered if recovered is not None else await self._store.get_mint_record(ref)

    async def put_mint_record(self, record: MintRecord) -> None:
        await self._store.put_mint_record(record)

    async def get_anchor_record(self, anchor_key: str) -> AnchorRecord | None:
        return await self._store.get_anchor_record(anchor_key)

    async def put_anchor_record(self, record: AnchorRecord) -> None:
        await self._store.put_anchor_record(record)

    async def list_frames(self) -> list[FrameListing]:
        return await self._store.list_frames()

    async def put(
        self, ref: FrameRef, *, frame: Frame, trace: StoredFrameTrace, writer: str
    ) -> None:
        await self._store.put(ref, frame=frame, trace=trace, writer=writer)

    async def get(self, ref: FrameRef) -> tuple[Frame, StoredFrameTrace] | None:
        return await self._store.get(ref)

    async def open(self, ref: FrameRef) -> HeldFrame | None:
        return await self._store.open(ref)

    async def aclose(self) -> None:
        await self._store.aclose()


def _call_failure(exc: LiveApisError) -> tuple[Reason, str]:
    return Reason.APIS_FAILURE, f"status={exc.status} code={exc.code}"


async def _recipe_or_failure(
    ref: FrameRef, *, store: _RunStore
) -> dict[str, Any] | tuple[Reason, str]:
    """`ref`'s recipe, or why none can be built."""
    try:
        return await build_recipe(ref, store=store, recover=store.recover)
    except RecipeAncestorMissingError as exc:
        return Reason.MISSING_ANCESTOR, _pair(exc.ref)
    except RecipeRootUnrecoverableError as exc:
        return Reason.ROOT_UNRECOVERABLE, f"{_pair(exc.ref)} {exc.reason}"
    except RecipeTraceUnusableError as exc:
        return Reason.TRACE_UNUSABLE, f"{_pair(exc.ref)} {exc.reason}"
    except RecipeAnchorError as exc:
        return Reason.ANCHOR_UNRESOLVED, f"{_pair(exc.ref)} {exc.reason}"


async def _unbuilt(
    ref: FrameRef, failure: tuple[Reason, str], *, client: LiveApisClient
) -> tuple[Reason, str]:
    """The outcome of a frame no recipe was built for: `already_stored` when apis
    holds one from the frame's publish, else the build failure."""
    reason, detail = failure
    held = await client.read_recipe(spec_id=ref.spec_id, content_version=ref.content_version)
    if held is None:
        return failure
    return Reason.ALREADY_STORED, f"not rebuilt: {reason.value} {detail}"


async def _compare(
    ref: FrameRef, recipe: dict[str, Any], *, client: LiveApisClient
) -> tuple[Reason, str | None]:
    """What a write of `recipe` would meet, from the recipe apis holds now."""
    held = await client.read_recipe(spec_id=ref.spec_id, content_version=ref.content_version)
    if held is None:
        return Reason.WOULD_STORE, None
    if held.get("normal_form_hash") != recipe["normal_form_hash"]:
        return Reason.CONFLICT, _HASH_CONFLICT
    if held.get("replay_key") != recipe["replay_key"]:
        return Reason.CONFLICT, _REPLAY_KEY_CONFLICT
    return Reason.ALREADY_STORED, None


async def _store_recipe(
    ref: FrameRef, recipe: dict[str, Any], *, client: LiveApisClient
) -> tuple[Reason, str | None]:
    try:
        written = await client.put_recipe(
            spec_id=ref.spec_id, content_version=ref.content_version, recipe=recipe
        )
    except LiveApisError as exc:
        if exc.code == _SNAPSHOT_NOT_FOUND:
            return Reason.NOT_PUBLISHED, None
        if exc.code == PUBLISH_CONFLICT:
            return Reason.CONFLICT, exc.constraint_id
        raise
    return (Reason.STORED if written.created else Reason.ALREADY_STORED), None


async def _backfill_frame(
    listing: FrameListing, *, store: _RunStore, client: LiveApisClient, write: bool
) -> FrameOutcome:
    ref = listing.ref
    try:
        recipe = await _recipe_or_failure(ref, store=store)
        if isinstance(recipe, tuple):
            reason, detail = await _unbuilt(ref, recipe, client=client)
        elif write:
            reason, detail = await _store_recipe(ref, recipe, client=client)
        else:
            reason, detail = await _compare(ref, recipe, client=client)
    except LiveApisError as exc:
        reason, detail = _call_failure(exc)
    except Exception as exc:
        # One unreadable object must not end a walk of the whole bucket. The frame is
        # reported and the run's exit status says a rerun is needed.
        logger.exception("recipe backfill failed on %s", _pair(ref))
        reason, detail = Reason.UNEXPECTED_ERROR, type(exc).__name__
    return FrameOutcome(ref=ref, created_at=listing.created_at, reason=reason, detail=detail)


def _utcnow() -> datetime:
    return datetime.now(UTC)


async def run_backfill(
    *,
    store: MaterialisationStore,
    client: LiveApisClient,
    write: bool = False,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int | None = None,
    now: Callable[[], datetime] = _utcnow,
) -> BackfillReport:
    """Walk `store`'s derived frames oldest first and store each one's recipe.

    Args:
        store: The materialisation store to walk.
        client: apis, with the datasets principal set.
        write: Put recipes to apis and recovered mint records to `store`. Off,
            the run reads both and writes neither.
        since: Take only frames written at or after this instant.
        until: Take only frames written before this instant.
        limit: Take at most this many frames, the oldest of those in range.
        now: The clock the report's ages are measured from.

    Raises:
        LiveApisError: apis refused or failed the first call, which reads the
            recipe of a derived pair no frame has. No frame was read.
    """
    await client.read_recipe(
        spec_id=_PREFLIGHT_FRAME.spec_id, content_version=_PREFLIGHT_FRAME.content_version
    )
    held = await store.list_frames()
    derived = [
        listing for listing in held if listing.ref.spec_id.startswith(_DERIVED_SPEC_ID_PREFIX)
    ]
    selected = [
        listing
        for listing in derived
        if (since is None or listing.created_at >= since)
        and (until is None or listing.created_at < until)
    ][:limit]

    run_store = _RunStore(store, client=client, write=write)
    outcomes: dict[int, FrameOutcome] = {}
    pending = iter(enumerate(selected))

    async def work() -> None:
        for index, listing in pending:
            outcomes[index] = await _backfill_frame(
                listing, store=run_store, client=client, write=write
            )

    async with asyncio.TaskGroup() as group:
        for _ in range(FRAMES_IN_FLIGHT):
            group.create_task(work())

    return BackfillReport(
        write=write,
        at=now(),
        frames_held=len(held),
        derived_held=len(derived),
        oldest_created_at=held[0].created_at if held else None,
        outcomes=tuple(outcomes[index] for index in range(len(selected))),
    )


class Serving(StrEnum):
    """Whether apis serves one derived frame, as its manifest route answers."""

    SERVED = "served"
    # Not served before the run, and the run's publish made apis serve it.
    PUBLISHED = "published"
    # `snapshot_not_found` or `artifact_expired`, which a publish can clear.
    UNSERVED = "unserved"
    # `snapshot_revoked`: apis took the frame down, and no publish brings it back.
    REVOKED = "revoked"
    # apis answered outside these, or the frame could not be read, so whether it
    # is served is unknown. A rerun may settle it.
    UNREADABLE = "unreadable"


@dataclass(frozen=True, kw_only=True)
class ServingOutcome:
    """One derived frame's serving. `detail` is the manifest's refusal code, what
    kept a publish from serving the frame, or a failed call's status and code."""

    ref: FrameRef
    created_at: datetime
    serving: Serving
    detail: str | None = None

    def line(self) -> str:
        """The outcome as one JSON line."""
        return json.dumps(
            {
                "spec_id": self.ref.spec_id,
                "content_version": self.ref.content_version,
                "written": _stamp(self.created_at),
                "serving": self.serving.value,
                "detail": self.detail,
            }
        )


@dataclass(frozen=True, kw_only=True)
class ServingReport:
    """What one serving run found. `outcomes` is in walk order, oldest frame first."""

    publish: bool
    outcomes: tuple[ServingOutcome, ...]

    def counts(self) -> Counter[Serving]:
        return Counter(outcome.serving for outcome in self.outcomes)

    @property
    def clear(self) -> bool:
        """Whether apis serves every frame it did not take down."""
        counts = self.counts()
        return counts[Serving.UNSERVED] == 0 and counts[Serving.UNREADABLE] == 0

    def render(self) -> str:
        """One JSON line per frame apis did not serve before the run, then one
        summary line."""
        counts = self.counts()
        summary = {
            "mode": "publish_unserved" if self.publish else "count_unserved",
            "legacy_pairs": len(self.outcomes),
            **{serving.value: counts[serving] for serving in Serving},
            # A card's frame is published before the card is written, so no card
            # draws on a `snapshot_not_found` pair, but a frame ref in a
            # conversation's history can name one. The job reads no conversation.
            "reachable": "not_checked",
        }
        return "\n".join(
            [
                *(o.line() for o in self.outcomes if o.serving is not Serving.SERVED),
                json.dumps(summary),
            ]
        )


def _refusal_code(exc: LiveApisError) -> Serving | None:
    if exc.code in _UNSERVED_CODES:
        return Serving.UNSERVED
    if exc.code == _SNAPSHOT_REVOKED:
        return Serving.REVOKED
    return None


async def _serving(ref: FrameRef, *, client: LiveApisClient) -> tuple[Serving, str | None]:
    """Whether apis serves `ref` now, from its derived manifest."""
    try:
        await client.read_derived_manifest(spec_id=ref.spec_id, content_version=ref.content_version)
    except LiveApisError as exc:
        serving = _refusal_code(exc)
        if serving is None:
            return Serving.UNREADABLE, f"status={exc.status} code={exc.code}"
        return serving, exc.code
    return Serving.SERVED, None


async def _publish_recipe(
    ref: FrameRef, *, store: _RunStore, client: LiveApisClient
) -> dict[str, Any] | str:
    """The recipe to publish `ref` with: the one built from the bucket, else the one
    apis holds for it, as a frame past retention can hold. Without either, why
    none could be built."""
    recipe = await _recipe_or_failure(ref, store=store)
    if not isinstance(recipe, tuple):
        return recipe
    held = await client.read_recipe(spec_id=ref.spec_id, content_version=ref.content_version)
    if held is not None:
        return dict(held)
    reason, detail = recipe
    return f"recipe_unbuilt {reason.value} {detail}"


async def _publish_unserved(
    ref: FrameRef,
    *,
    store: _RunStore,
    client: LiveApisClient,
    publish: PublishFrame,
    publishing: asyncio.Lock,
) -> tuple[Serving, str | None]:
    """Publish the unserved `ref` with its recipe, and read whether apis serves it."""
    recipe = await _publish_recipe(ref, store=store, client=client)
    if isinstance(recipe, str):
        return Serving.UNSERVED, recipe
    # One publish at a time: each decodes the whole frame and claims its rows.
    async with publishing:
        published = await publish(
            spec_id=ref.spec_id, content_version=ref.content_version, recipe=recipe
        )
    if isinstance(published, Refusal):
        return Serving.UNSERVED, f"publish_refused {published.error}"
    serving, code = await _serving(ref, client=client)
    if serving is not Serving.SERVED:
        return serving, f"after publish {code}"
    if isinstance(published, NormalFormConflict):
        return Serving.PUBLISHED, "normal_form_conflict"
    return Serving.PUBLISHED, "created" if published else "relinked"


async def _serve_frame(
    listing: FrameListing,
    *,
    store: _RunStore,
    client: LiveApisClient,
    publish: PublishFrame | None,
    publishing: asyncio.Lock,
) -> ServingOutcome:
    ref = listing.ref
    try:
        serving, detail = await _serving(ref, client=client)
        if serving is Serving.UNSERVED and publish is not None:
            serving, detail = await _publish_unserved(
                ref, store=store, client=client, publish=publish, publishing=publishing
            )
    except LiveApisError as exc:
        serving, detail = Serving.UNREADABLE, f"status={exc.status} code={exc.code}"
    except Exception as exc:
        # As in the recipe walk: one unreadable object must not end the walk.
        logger.exception("serving check failed on %s", _pair(ref))
        serving, detail = Serving.UNREADABLE, type(exc).__name__
    return ServingOutcome(ref=ref, created_at=listing.created_at, serving=serving, detail=detail)


async def run_serving(
    *,
    store: MaterialisationStore,
    client: LiveApisClient,
    publish: PublishFrame | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int | None = None,
) -> ServingReport:
    """Walk `store`'s derived frames oldest first and read whether apis serves each.

    Args:
        store: The materialisation store to walk.
        client: apis. The count needs no principal; a publish run reads recipes
            with the datasets principal.
        publish: Publishes a frame the store holds to apis with its recipe. Given,
            each frame apis answers `snapshot_not_found` or `artifact_expired` for
            is published and its manifest read again, and a recovered mint record
            is written to `store`. `None`, the run writes nothing anywhere.
        since: Take only frames written at or after this instant.
        until: Take only frames written before this instant.
        limit: Take at most this many frames, the oldest of those in range.

    Raises:
        LiveApisError: apis failed the first call, which reads the manifest of a
            derived pair no frame has and expects `snapshot_not_found`, or, for a
            publish run, refused the recipe read that tests the principal. No
            frame was read.
    """
    try:
        await client.read_derived_manifest(
            spec_id=_PREFLIGHT_FRAME.spec_id, content_version=_PREFLIGHT_FRAME.content_version
        )
    except LiveApisError as exc:
        if exc.code != _SNAPSHOT_NOT_FOUND:
            raise
    if publish is not None:
        await client.read_recipe(
            spec_id=_PREFLIGHT_FRAME.spec_id, content_version=_PREFLIGHT_FRAME.content_version
        )
    selected = [
        listing
        for listing in await store.list_frames()
        if listing.ref.spec_id.startswith(_DERIVED_SPEC_ID_PREFIX)
        and (since is None or listing.created_at >= since)
        and (until is None or listing.created_at < until)
    ][:limit]

    run_store = _RunStore(store, client=client, write=publish is not None)
    publishing = asyncio.Lock()
    outcomes: dict[int, ServingOutcome] = {}
    pending = iter(enumerate(selected))

    async def work() -> None:
        for index, listing in pending:
            outcomes[index] = await _serve_frame(
                listing, store=run_store, client=client, publish=publish, publishing=publishing
            )

    async with asyncio.TaskGroup() as group:
        for _ in range(FRAMES_IN_FLIGHT):
            group.create_task(work())

    return ServingReport(
        publish=publish is not None,
        outcomes=tuple(outcomes[index] for index in range(len(selected))),
    )


class BackfillSettings(BaseSettings):
    """The three settings the job needs, read as the services read them."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    dfo_apis_url: str | None = None
    datasets_first_party_principal: str | None = None
    frame_store_bucket: str | None = None

    def missing(self) -> list[str]:
        """The env var of every setting that is unset or blank."""
        return [
            name.upper()
            for name in type(self).model_fields
            if not (getattr(self, name) or "").strip()
        ]


def _instant(text: str) -> datetime:
    moment = datetime.fromisoformat(text)
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m harness.recipe_backfill",
        description="Store in dfo-apis the recipe of every derived frame in the "
        "materialisation bucket, or count and publish the derived frames dfo-apis does not serve. "
        "Reads only, unless --write or --publish-unserved is given.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        dest="write",
        action="store_false",
        help="build and compare, write nothing (the default)",
    )
    mode.add_argument(
        "--write",
        dest="write",
        action="store_true",
        help="store recipes in dfo-apis and recovered mint records in the bucket",
    )
    mode.add_argument(
        "--count-unserved",
        dest="serving",
        action="store_const",
        const="count",
        help="read whether dfo-apis serves each derived frame, write nothing",
    )
    mode.add_argument(
        "--publish-unserved",
        dest="serving",
        action="store_const",
        const="publish",
        help="publish to dfo-apis, with its recipe, each derived frame it does not serve",
    )
    parser.add_argument(
        "--since",
        type=_instant,
        metavar="ISO",
        help="only frames written at or after this instant (UTC when no offset is given)",
    )
    parser.add_argument(
        "--until", type=_instant, metavar="ISO", help="only frames written before this instant"
    )
    parser.add_argument(
        "--limit", type=int, metavar="N", help="at most N frames, the oldest in range"
    )
    parser.set_defaults(write=False, serving=None)
    return parser.parse_args(argv)


async def _run(arguments: argparse.Namespace, settings: BackfillSettings) -> BackfillReport:
    assert settings.dfo_apis_url is not None  # `main` refuses a missing setting
    store = build_store(bucket_name=settings.frame_store_bucket)
    try:
        async with LiveApisClient(
            base_url=settings.dfo_apis_url,
            datasets_principal=settings.datasets_first_party_principal,
            auth=apis_auth_provider(base_url=settings.dfo_apis_url),
        ) as client:
            return await run_backfill(
                store=store,
                client=client,
                write=arguments.write,
                since=arguments.since,
                until=arguments.until,
                limit=arguments.limit,
            )
    finally:
        await store.aclose()


async def _run_serving(arguments: argparse.Namespace, settings: BackfillSettings) -> ServingReport:
    assert settings.dfo_apis_url is not None  # `main` refuses a missing setting
    store = build_store(bucket_name=settings.frame_store_bucket)
    auth = apis_auth_provider(base_url=settings.dfo_apis_url)
    publishing = arguments.serving == "publish"
    # The publish door's body is read from the process's store
    # (`presentation_mcp.frame_publish.publish_body_for`).
    set_store(store)
    try:
        async with (
            LiveApisClient(
                base_url=settings.dfo_apis_url,
                datasets_principal=settings.datasets_first_party_principal,
                auth=auth,
            ) as client,
            PlatformAssembler(
                settings=PresentationSettings(
                    dfo_apis_url=settings.dfo_apis_url,
                    datasets_first_party_principal=settings.datasets_first_party_principal,
                ),
                auth=auth,
            ) as assembler,
        ):
            return await run_serving(
                store=store,
                client=client,
                publish=assembler.publish_frame if publishing else None,
                since=arguments.since,
                until=arguments.until,
                limit=arguments.limit,
            )
    finally:
        set_store(None)
        await store.aclose()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the job and print its report. Returns the exit status."""
    arguments = _arguments(argv)
    settings = BackfillSettings()
    if missing := settings.missing():
        print(f"recipe backfill: set {', '.join(missing)}", file=sys.stderr)
        return 2
    try:
        if arguments.serving is not None:
            serving = asyncio.run(_run_serving(arguments, settings))
            print(serving.render())
            return 0 if serving.clear else 1
        report = asyncio.run(_run(arguments, settings))
    except LiveApisError as exc:
        print(
            "recipe backfill: dfo-apis refused or failed the first call"
            f" (status={exc.status} code={exc.code}); no frame was read",
            file=sys.stderr,
        )
        return 2
    print(report.render())
    return 0 if report.settled else 1


if __name__ == "__main__":
    sys.exit(main())
