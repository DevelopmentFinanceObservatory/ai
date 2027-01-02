"""Rolling frame classification and exact-window reads during rollback."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal

from analysis_mcp.runner.derived import DerivedUnread
from common.apis.client import LiveApisClient
from common.apis.errors import LiveApisError
from common.apis.recipe import recipe_migration
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord, read_mint_record
from common.materialisation.records.record_lookup import frame_lookup_client, record_lookup_client
from common.materialisation.records.record_verdict import Verdict, frame_verdict
from common.materialisation.stores.holder import get_store
from common.materialisation.trace import MaterialisationTrace
from dfo_analysis_engine.spec.rolling import canonical_populations

from harness.cards.frames.legacy.derived import derived_recipe
from harness.cards.rolling.cards import (
    _DATASET_UNHELD,
    _FRAME_UNAVAILABLE,
    _INTEGRITY_FAILED,
    _UNAVAILABLE,
    MAX_FRAMES_KEPT,
    CardWithheld,
    RollingFrame,
    WindowUnread,
    _dataset_window,
    _definition,
    _FrameKey,
    _MissingAnchor,
    _refused_frame,
    _relative,
    _Stated,
    _unread_code,
    identity_window,
    logger,
    recipe_pending,
)

_DERIVED_PREFIX = "ops_"
_ROLLING = "rolling"
_RECIPE_NOT_FOUND = "recipe_not_found"
_STEP_NAMES: Final = frozenset({"as", "input", "of"})

_VERSION_UNHELD = frozenset(
    {"snapshot_not_found", "spec_not_found", "snapshot_revoked", "artifact_expired"}
)
_MISSING_FRAME = _DATASET_UNHELD | {(404, "version_unknown")}


def frame_periods(recipe: Mapping[str, Any]) -> frozenset[str]:
    """The periods of a rolling recipe that were worked out from the latest data:
    its anchor's period, and each window bound and filter value a rolling
    reference governs. A bound the plan stated as a fixed year is not one. A
    recipe with a null anchor, which `RollingCards.frame` refuses, gives the
    latter alone."""
    anchor = recipe["anchor"]
    periods = {str(anchor["period"])} if anchor is not None else set()

    def walk(node: Mapping[str, Any]) -> None:
        if "root" in node:
            return
        parameters = node["op_spec"]["parameters"]
        overlay = parameters.get(_ROLLING)
        if isinstance(overlay, Mapping):
            periods.update(
                str(parameters[name]) for name, reference in overlay.items() if _relative(reference)
            )
        periods.update(
            str(predicate["value"])
            for predicate in parameters.get("predicates", ())
            if _relative(predicate.get(_ROLLING))
        )
        for child in node["inputs"].values():
            walk(child)

    walk(recipe["tree"])
    return frozenset(periods)


def relative_offsets(steps: Iterable[Mapping[str, Any]]) -> frozenset[int]:
    """The years the `steps` of a derived definition count against the latest one, each as its
    distance from it, with 0 for the latest itself: `"latest"`, `{"latest": -3}`, and the
    first of `{"last": 3}`. Empty for steps that name none."""
    offsets: set[int] = set()

    def walk(value: object, name: str = "") -> None:
        if isinstance(value, Mapping):
            if isinstance(back := value.get("latest"), int):
                offsets.update((0, back))
            if isinstance(last := value.get("last"), int):
                offsets.update((0, 1 - last))
            for key, member in value.items():
                walk(member, key)
        elif isinstance(value, list):
            for member in value:
                walk(member, name)
        elif value == "latest" and name not in _STEP_NAMES:
            offsets.add(0)

    walk(list(steps))
    return frozenset(offsets)


def _rolling_populations(tree: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The populations the rolling op-specs of `tree` carry. The runner gives
    an anchor only to a tree whose rolling op-specs all carry one list."""
    if "root" in tree:
        return []
    overlay = tree["op_spec"]["parameters"].get(_ROLLING)
    if isinstance(overlay, Mapping):
        return canonical_populations(overlay["population"])
    for child in tree["inputs"].values():
        if found := _rolling_populations(child):
            return found
    return []


@dataclass(frozen=True, kw_only=True)
class Retrievals:
    """The retrievals a frame rests on (`LegacyRollingReader.retrievals`): the mint `records`
    read, and how many more it rests on whose record failed its integrity check
    (`unreadable`)."""

    records: tuple[MintRecord, ...]
    unreadable: int = 0

    @property
    def count(self) -> int:
        """How many retrievals the frame rests on, readable or not."""
        return len(self.records) + self.unreadable


@dataclass(frozen=True, kw_only=True)
class _Fixed:
    """A derived frame that does not roll, with the recipe it was found from, kept with
    the frame so `fixed_recipe` answers for every frame kept."""

    recipe: Mapping[str, Any]


@dataclass(frozen=True, kw_only=True)
class _Withheld:
    """A kept `CardWithheld`, as data, so no raised exception and the frames its
    traceback holds outlive the raise."""

    refusal: dict[str, Any]
    # The recipe the refusal was found in, which a window read of the frame uses.
    recipe: Mapping[str, Any] | None = None

    missing_anchor: bool = False

    def raised(self) -> CardWithheld:
        """A new `CardWithheld` carrying this refusal."""
        return _MissingAnchor(self.refusal) if self.missing_anchor else CardWithheld(self.refusal)


def _walk_withheld(exc: Exception) -> CardWithheld:
    """`rolling_replay_refused` for a stored recipe whose tree could not be read."""
    logger.error("a card was withheld: the tree of a stored recipe raised %r", exc, exc_info=exc)
    return _refused_frame()


async def _recipe_of(frame: FrameRef) -> dict[str, Any]:
    """The recipe dfo-apis' analysis runner stored with the derived frame `frame`
    (`harness.cards.frames.legacy.derived.derived_recipe`).

    Raises:
        DerivedUnread: dfo-apis does not serve the frame, or stored it without a
            recipe (`recipe_not_found`).
    """
    recipe = await derived_recipe(frame)
    if recipe is None:
        raise DerivedUnread(
            code="recipe_not_found",
            retryable=False,
            detail="dfo-apis stored the frame without a recipe",
        )
    return recipe


def _settled(recipe: Mapping[str, Any]) -> bool:
    """Whether `recipe` is in the form dfo-apis' recipe migration makes canonical
    (`common.apis.recipe.recipe_migration`), which no later migration run rewrites. A
    recipe in any other form, `frozen` included, may be rewritten under its pair."""
    return recipe_migration(recipe) == "migrated"


def _log_no_recipe(frame: FrameRef, exc: Exception) -> None:
    logger.warning(
        "no recipe for %s at %s, so its cards are written as fixed: %s",
        frame.spec_id,
        frame.content_version,
        exc,
    )


async def _apis_definition(dataset: FrameRef) -> Mapping[str, Any] | str | None:
    """The identity of the definition the dataset version `dataset` was minted under, as
    dfo-apis' manifest of the version states it, read through the process's dfo-apis
    client (`common.materialisation.records.record_lookup.record_lookup_client`). `None` when the process holds
    no client. A failed read answers the code a card refuses with when no other stored
    object states the window: dfo-apis' own code for a version it does not hold
    (`_VERSION_UNHELD`), else `_unread_code`'s."""
    client = record_lookup_client()
    if client is None:
        return None
    from common.apis.legacy.datasets import legacy_datasets  # noqa: PLC0415 -- rollback only

    try:
        definition = await legacy_datasets(client).read_version_definition(
            spec_id=dataset.spec_id, content_version=dataset.content_version
        )
    except LiveApisError as exc:
        if exc.code in _VERSION_UNHELD:
            logger.warning("dfo-apis holds no version %s: %s", dataset, exc.code)
            return exc.code
        return _unread_code(exc, f"the version {dataset}")
    return definition["identity"]


async def _held_as_derived(frame: FrameRef) -> bool | None:
    """Whether the store holds `frame` with a trace that names a derivation, as a derived
    dataset's does and no other's. `None` for a frame it does not hold or cannot read."""
    try:
        trace = await get_store().get_trace(frame)
    except Exception:
        # Broad on purpose: the store's failures belong to its backend.
        logger.warning("frame %s unreadable", frame.spec_id, exc_info=True)
        return None
    return trace.derivation is not None if isinstance(trace, MaterialisationTrace) else None


async def _moving_periods(
    client: LiveApisClient, dataset_id: str, version_id: str
) -> frozenset[str] | None:
    """The periods the relative years of the derived dataset version resolved to, its rolling
    inputs' own included. `None` for a base dataset, and for a calculation that names no
    relative year and reads no such one.

    Raises:
        LiveApisError: dfo-apis did not serve the dataset or the version.
    """
    definition = await client.read_rolling_definition(dataset_id=dataset_id)
    if definition is None or not (steps := definition.get("steps")):
        return None
    facts = await client.read_dataset_version(dataset_id=dataset_id, content_version=version_id)
    built = facts.get("inputs") or {}
    try:
        read = await asyncio.gather(
            *(
                _moving_periods(client, str(source), str(built[name]))
                for name, source in definition["inputs"].items()
                if name in built
            )
        )
    except LiveApisError as exc:
        # A missing input says nothing about whether the calculation itself rolls.
        if (exc.status, exc.code) in _MISSING_FRAME:
            raise _refused_frame() from exc
        raise
    moving = [periods for periods in read if periods is not None]
    offsets = relative_offsets(steps)
    if not offsets and not moving:
        return None
    latest = str((facts.get("resolved_periods") or {}).get("period") or "")
    own = {str(int(latest) + offset) for offset in offsets} if latest.isdecimal() else set()
    return frozenset(own).union(*moving)


class LegacyRollingReader:
    """Classify frames and read exact windows during rollback."""

    def __init__(self) -> None:
        # Only settled recipes and public version facts are kept by pair.
        self._frames: OrderedDict[_FrameKey, RollingFrame | _Withheld | _Fixed | None] = (
            OrderedDict()
        )
        self._fixed: OrderedDict[_FrameKey, Mapping[str, Any]] = OrderedDict()

    async def frame(self, frame: FrameRef) -> RollingFrame | None:
        """Read whether this exact frame rolls, using the recorded runner or version."""
        key = (frame.spec_id, frame.content_version)
        if key in self._frames:
            self._frames.move_to_end(key)
            held = self._frames[key]
            if isinstance(held, _Withheld):
                raise held.raised()
            return None if isinstance(held, _Fixed) else held
        if frame.spec_id.startswith(_DERIVED_PREFIX):
            return await self._recipe_frame(frame)
        return await self._version_frame(frame)

    async def _version_frame(self, frame: FrameRef) -> RollingFrame | None:
        """Rollout-off classification of a `spec_` pair from its trace or public facts."""
        derived = await _held_as_derived(frame)
        client = record_lookup_client() if derived is not None else frame_lookup_client()
        if client is None:
            return None
        key = (frame.spec_id, frame.content_version)
        if derived is False:
            self._keep(key, None)
            return None
        try:
            periods = await _moving_periods(client, frame.spec_id, frame.content_version)
        except LiveApisError as exc:
            if (exc.status, exc.code) in _MISSING_FRAME:
                return None
            if _unread_code(exc, f"the calculation of {frame.spec_id}") == _UNAVAILABLE:
                raise recipe_pending(frame.spec_id) from exc
            raise _refused_frame() from exc
        found = None if periods is None else RollingFrame(ref=frame, periods=periods)
        self._keep(key, found)
        return found

    def _keep(self, key: _FrameKey, found: RollingFrame | _Withheld | _Fixed | None) -> None:
        self._frames[key] = found
        while len(self._frames) > MAX_FRAMES_KEPT:
            self._frames.popitem(last=False)

    async def _recipe_frame(self, frame: FrameRef) -> RollingFrame | None:
        """`frame` of an `ops_` pair, from the recipe dfo-apis' analysis runner stored with
        it. One dfo-apis' recipe migration may still rewrite is read again on each write."""
        key = (frame.spec_id, frame.content_version)
        try:
            recipe = await _recipe_of(frame)
        except DerivedUnread as exc:
            if exc.retryable:
                # The same read may succeed shortly, so whether the frame rolls is
                # unknown, and a card written now would be fixed or refused wrongly.
                raise recipe_pending(frame.spec_id) from exc
            # A missing or expired stored frame has no live recipe to replay. Its
            # explicit years remain usable, but relative years require a window.
            if exc.code not in {
                _RECIPE_NOT_FOUND,
                "snapshot_not_found",
                "spec_not_found",
                "artifact_expired",
            }:
                # Keep the upstream reason for window readers. Only recognised codes
                # can be passed through directly to a writer.
                code = _UNAVAILABLE if exc.code == "upstream_error" else exc.code
                raise WindowUnread(
                    code,
                    f"dfo-apis did not serve {frame.spec_id}: {exc.code}",
                    frame=frame.model_dump(),
                    refusal=(
                        None
                        if code in _VERSION_UNHELD or code in {_UNAVAILABLE, "recipe_frozen"}
                        else _refused_frame().refusal
                    ),
                ) from exc
            # Not kept, because dfo-apis may hold the missing part on a later read.
            _log_no_recipe(frame, exc)
            # An empty recipe records that dfo-apis holds none (`recipe_not_found`), so the
            # window read finds no root to read the window from and treats it as unknown;
            # any other code is kept as the reason the read failed.
            self._keep_fixed(key, {} if exc.code == _RECIPE_NOT_FOUND else {"unread": exc.code})
            return None
        found: RollingFrame | _Withheld | None = None
        try:
            # A tree with no rolling op-spec carries no population.
            populations = _rolling_populations(recipe["tree"])
            if populations and recipe["anchor"] is not None:
                found = RollingFrame(
                    ref=frame,
                    periods=frame_periods(recipe),
                    populations=populations,
                    recipe=recipe,
                )
            elif populations:
                logger.warning("the rolling recipe of %s has no anchor", frame.spec_id)
                found = _Withheld(
                    refusal=_refused_frame().refusal, recipe=recipe, missing_anchor=True
                )
        except Exception as exc:
            # Broad on purpose: the tree is stored JSON that any member of can be unreadable.
            found = _Withheld(refusal=_walk_withheld(exc).refusal, recipe=recipe)
        if _settled(recipe):
            self._keep(key, _Fixed(recipe=recipe) if found is None else found)
        elif not isinstance(found, RollingFrame):
            # Read again on every call, so kept only for the call that is reading it. A
            # refusal of the recipe keeps it too: a card that gets past it, a revise of the
            # title alone, is judged on the window the recipe's root states.
            self._keep_fixed(key, recipe)
        if isinstance(found, _Withheld):
            raise found.raised()
        return found

    def _keep_fixed(self, key: _FrameKey, recipe: Mapping[str, Any]) -> None:
        """Keep `recipe` for `fixed_recipe` of a frame not kept in `_frames`."""
        self._fixed[key] = recipe
        self._fixed.move_to_end(key)
        while len(self._fixed) > MAX_FRAMES_KEPT:
            self._fixed.popitem(last=False)

    def fixed_recipe(self, ref: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """The recipe of the derived frame `ref` that `frame` found does not roll, or whose
        rolling recipe it refused, as it read it. A frame kept (`MAX_FRAMES_KEPT`) keeps
        its recipe with it; any other has the one the last call read. `None` when `frame`
        has read none. An empty recipe stands for a frame dfo-apis holds none of
        (`recipe_not_found`), and `{"unread": code}` for one it did not serve for another
        reason that retrying does not mend."""
        key = (str(ref.get("spec_id")), str(ref.get("content_version")))
        held = self._frames.get(key)
        if isinstance(held, _Fixed | _Withheld):
            return held.recipe
        return self._fixed.get(key)

    async def retrievals(self, ref: Mapping[str, Any]) -> Retrievals:
        """The retrievals the frame `ref` rests on. A dataset frame rests on its own mint
        record, the store's, else the one dfo-apis names
        (`common.materialisation.records.record_verdict.frame_verdict`), and on none when neither names it. A
        derived frame rests on its recipe's roots, read from the recipe `frame` keeps, so a
        card reads the recipe once.

        Raises:
            WindowUnread: The record or recipe could not be read just now
                (`service_unavailable`); the file a dataset frame was read from aged out
                (`frame_expired`) or its version was taken down (`snapshot_revoked`); or
                dfo-apis holds no recipe of a derived frame (`recipe_not_found`) or does
                not serve it (its own code).
        """
        spec_id = str(ref.get("spec_id", ""))
        if not spec_id.startswith(_DERIVED_PREFIX):
            read = await frame_verdict(spec_id, str(ref.get("content_version")), logger=logger)
            if read.record is not None:
                return Retrievals(records=(read.record,))
            match read.verdict:
                case Verdict.RETRY:
                    raise WindowUnread(_UNAVAILABLE, f"the record of {spec_id} was not read")
                case Verdict.GONE:
                    raise WindowUnread(
                        "frame_expired", f"the file of {spec_id} aged out", frame=ref
                    )
                case Verdict.REVOKED:
                    raise WindowUnread("snapshot_revoked", f"{spec_id} was taken down", frame=ref)
                case Verdict.UNDECODABLE:
                    logger.error("the mint record of %s fails its integrity check", spec_id)
                    return Retrievals(records=(), unreadable=1)
            return Retrievals(records=())
        # `admit` has read the recipe already (`frame`), so only a frame it kept nothing of
        # is read here: a rolling one, or one no card has asked about.
        recipe = self.fixed_recipe(ref)
        if recipe is None:
            try:
                if (
                    rolling := await self.frame(FrameRef.model_validate(ref))
                ) is not None and rolling.recipe is not None:
                    return self._roots(spec_id, rolling.recipe)
            except WindowUnread:
                raise
            except CardWithheld:
                # A withheld drawing may still have readable roots.
                pass
            recipe = self.fixed_recipe(ref)
        if recipe is None:
            raise WindowUnread(_UNAVAILABLE, f"no recipe of {spec_id} was read")
        if not recipe:
            raise WindowUnread(_RECIPE_NOT_FOUND, f"dfo-apis holds no recipe of {spec_id}")
        if unread := recipe.get("unread"):
            raise WindowUnread(str(unread), f"dfo-apis did not serve {spec_id}: {unread}")
        return self._roots(spec_id, recipe)

    @staticmethod
    def _roots(spec_id: str, recipe: Mapping[str, Any]) -> Retrievals:
        """The retrievals a derived frame's `recipe` names as its roots."""
        records: list[MintRecord] = []
        unreadable = 0
        for root in recipe.get("roots") or []:
            try:
                records.append(read_mint_record(root))
            except ValueError as exc:
                logger.error("a root of %s is no mint record: %r", spec_id, exc)
                unreadable += 1
        return Retrievals(records=tuple(records), unreadable=unreadable)

    async def read_window(self, drawn: FrameRef) -> Mapping[str, Any] | None:
        """Read the window of a retained frame from its own or its roots' retrievals."""
        ref = drawn.model_dump()
        spec_id = drawn.spec_id
        found = await self.retrievals(ref)
        derived = spec_id.startswith(_DERIVED_PREFIX)
        if found.count > 1 or (derived and found.count == 0):
            return None
        record = found.records[0] if found.records else None
        failed = found.unreadable > 0
        # The code a failed dfo-apis read refuses with, when nothing else states the window.
        unread: str | None = None
        if record is not None or not derived:
            stated = (
                await _dataset_window(spec_id)
                if record is None
                else await self._recorded_window(record)
            )
            if isinstance(stated, _Stated):
                return stated.window
            if stated is False:
                failed = True
            elif isinstance(stated, str):
                unread = stated
        if record is not None and isinstance(scoped := record.scope.get("window"), Mapping):
            return scoped
        code = unread or (_INTEGRITY_FAILED if failed else _FRAME_UNAVAILABLE)
        raise WindowUnread(code, f"no stored object states the window of {spec_id}")

    @staticmethod
    async def _recorded_window(record: MintRecord) -> _Stated | str | Literal[False] | None:
        """The window the definition of the dataset version `record` names states: the
        identity the definition store holds under its dataset, else the one dfo-apis'
        manifest of the version states (`_apis_definition`). `False` when the stored
        identity fails its check; a refusal code when dfo-apis' read failed; `None` when
        neither holds one.

        Raises:
            WindowUnread: The definition store could not be read.
        """
        identity = await _definition(record.dataset.spec_id)
        if identity is False:
            return False
        if identity is None:
            read = await _apis_definition(record.dataset)
            if read is None or isinstance(read, str):
                return read
            identity = read
        return _Stated(window=identity_window(identity))
