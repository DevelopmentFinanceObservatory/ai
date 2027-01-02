"""The conversation-scoped store for the manifest lineage of each frame.

A frame's *lineage* is the ordered tuple of `ProvenanceInput`s it rests on:
one for a retrieval's own frame, and one per upstream retrieval for a
derived frame (a join, a compare, a share of two datasets, and whatever is
built on top of them). Component assembly
(`harness.studio.clients.executor.McpExecutor`) reads the lineage of
the frame a component was written from to build its citation, sources,
warnings and freshness, and withholds the card when the frame has none.

A retrieval's own lineage is written by the direct-fetch path
(`McpExecutor._get_data`, called from the orchestrator's `fetch` tool) and by
the approved-plan path (a `get_data` step run through
`harness.pipeline.surface.tool_surface.ToolSurface`, observed by
`harness.studio.translate.recording.RecordingSurface`). `alias` writes a terminal frame's lineage
from the retrievals under it, with the count of distinct StatVars the frame itself
carries when the step that produced it declared one. A derived frame can
carry fewer StatVars than its retrievals resolved (a family frame filtered
to one member), so a card counts its indicators from that figure
(`ProvenanceStore.stat_var_count`). A frame can also carry more than its
declared count says: an analysis call that added up a retrieval's StatVars
leaves one ref standing for all of them, so that retrieval counts as the
StatVars the call added (`_carried_stat_var_count`).

Scoped per conversation (`harness.pipeline.surface.context.current_conversation_id`),
like `McpExecutor`'s other per-conversation state. Bounded two ways: an LRU
cap on frame keys within one conversation, and an LRU cap on the number of
conversation buckets held at once. The conversation-count cap does the
bounding. Nothing in this process observes a conversation ending (the
runtime entries `harness.turn.conversation.store.store.StudioStore` keeps in process have the
same gap) and the studio CLI mints a fresh conversation id per run, so each
run opens one more bucket that nothing closes. A single conversation rarely
holds more than a handful of frames awaiting a `write_component`, so the
per-bucket cap is headroom.

The store is in-process, so a frame's provenance lives on the instance that
recorded it. A card's lineage also lives with the card: each card write
commits the `CardLineage` of the frame it was drawn from
(`harness.turn.conversation.store.store.StudioStore.change_canvas`), and a write on a frame
this store does not hold puts the stored one back first
(`ProvenanceStore.restore`, called by `harness.studio.clients.executor.McpExecutor`), so
an edit on another instance or after a restart finds the card's frame here.
The lineage of each frame an open turn's state names is stored with the
turn too (`harness.turn.store.TurnStore`), and put back when a segment on
another instance or after a restart takes the turn over
(`ProvenanceStore.restore_frame`), so a card drawn after a pause finds the
frames the turn fetched or built before it. A frame no card was drawn from
and no open turn names has no stored lineage.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Protocol

from harness.pipeline.surface.retrieved import parse_retrieved, with_dataset_ref

logger = logging.getLogger(__name__)

# Per-conversation ceiling on the entries outside the keys the conversation's
# open turn names (`ProvenanceStore.keep`); least-recently-used eviction past it.
_MAX_MANIFESTS_PER_CONVERSATION = 64

# Global ceiling on the number of conversation buckets held at once;
# least-recently-used bucket eviction past it. See the module docstring for
# why this, not the per-bucket cap above, is the bound that matters.
_MAX_CONVERSATIONS = 256

_FrameKey = tuple[str | None, str | None]


@dataclass(frozen=True, slots=True)
class BothSidesVerb:
    """A verb whose result carries the StatVars of both frames it reads.

    `second_frame` is the argument it takes its second frame under, absent
    from a step whose two sides read one frame. `writes_own_stat_var` is set
    for a verb that writes every result row under `dcid:<its spec_id>`, a ref
    no graph node describes, which stands for the StatVars under both sides.
    """

    second_frame: str
    writes_own_stat_var: bool = False


# The analysis-mcp verbs whose result carries both sides' StatVars, by tool name.
BOTH_SIDES_VERBS: Mapping[str, BothSidesVerb] = {
    "compare": BothSidesVerb(second_frame="right_frame_ref", writes_own_stat_var=True),
    "join": BothSidesVerb(second_frame="right_frame_ref"),
    "sum_of": BothSidesVerb(second_frame="right_frame_ref", writes_own_stat_var=True),
    "quotient_of": BothSidesVerb(second_frame="denominator_frame_ref", writes_own_stat_var=True),
    "share_of": BothSidesVerb(second_frame="denominator_frame_ref", writes_own_stat_var=True),
}


@dataclass(frozen=True, slots=True)
class SourceName:
    """The source a search answer named for a retrieval (`names[kind=source]`): its
    provenance node `ref` and the `label` the answer gives it."""

    ref: str
    label: str


@dataclass(frozen=True, slots=True)
class ProvenanceInput:
    """One retrieval a frame rests on: its frame key, its mint manifest, and
    the spec_id its `get_data` call asked for (`requested_spec_id`), which a
    retrieval over a `scope` is served under another spec than; `None` when
    unknown, as for a retrieval restored from a run's record or stored
    before it was kept. `source_name` is the source the plan's search answer
    named for the retrieval, which `merged_manifest` names its source by; `None`
    for a retrieval no answer named and for a lineage stored before it was kept."""

    spec_id: str | None
    content_version: str | None
    manifest: dict[str, Any]
    requested_spec_id: str | None = None
    source_name: SourceName | None = None

    @property
    def served_ref(self) -> dict[str, str | None]:
        """The `{spec_id, content_version}` dfo-apis serves this retrieval's version
        under (`served_frame_ref`).

        The frame key can differ. A frame read with its places' types is held under a
        `content_version` of its own (`retrieval_frame_ref`), which the version routes
        do not serve.

        Raises:
            RetrievedError: If the manifest is not a version result.
        """
        return served_frame_ref(self.manifest)


# The retrievals a frame rests on, in workflow order. Never empty.
type Lineage = tuple[ProvenanceInput, ...]


@dataclass(frozen=True, slots=True)
class _Entry:
    """What the store holds for one frame: its lineage, the distinct
    StatVars the frame carries when its producing step declared a count, and
    the warnings that step's answer raised (`ProvenanceStore.warnings`)."""

    lineage: Lineage
    stat_var_count: int | None = None
    warnings: tuple[Mapping[str, Any], ...] = ()
    # The store's write counter when this entry was stored under its key
    # (`ProvenanceStore.held`).
    generation: int = 0


# The `write_component` outcome key `harness.studio.clients.executor.McpExecutor` hands a
# drawn card's `CardLineage` under, taken off the outcome before anything else
# reads it (`harness.studio.translate.recording.RecordingExecutor`).
CARD_LINEAGE_KEY = "card_lineage"

# The `write_component` argument a caller that already read a revised card's
# stored intent names the card's frame under (`harness.studio.edit.change`), so the
# executor need not read it again. Taken off before the call is sent.
CARD_FRAME_KEY = "card_frame_ref"


@dataclass(frozen=True, slots=True)
class CardLineage:
    """The lineage of the frame card `component_id` was drawn from, as the
    card's write commits it with the card.

    `frame` is the frame the platform's resolved revision names
    (`provenance.inputs[0]`), and `requested` the frame the write named when
    that is another pair: a rolling card written on a replayed frame
    (`harness.cards.rolling.cards`), or a retrieval named by its `frame_ref` and
    served under another pair (`retrieval_frame_ref`). `lineage` holds every member whole, manifest
    included, and `stat_var_count` the count `ProvenanceStore.alias` stored,
    `None` when it stored none. `warnings` are those stored with it
    (`ProvenanceStore.warnings`).
    """

    component_id: str
    frame: _FrameKey
    lineage: Lineage
    stat_var_count: int | None = None
    requested: _FrameKey | None = None
    warnings: tuple[Mapping[str, Any], ...] = ()

    def members_json(self) -> list[dict[str, Any]]:
        """`lineage` as the JSON list the card's lineage row stores."""
        return lineage_json(self.lineage)


def lineage_json(lineage: Lineage) -> list[dict[str, Any]]:
    """`lineage` as the JSON list a stored lineage row holds: each member's
    frame key and whole manifest, read back by `lineage_from_json`."""
    return [
        {
            "spec_id": member.spec_id,
            "content_version": member.content_version,
            "manifest": member.manifest,
            **(
                {"requested_spec_id": member.requested_spec_id}
                if member.requested_spec_id is not None
                else {}
            ),
            **(
                {
                    "source_name": {
                        "ref": member.source_name.ref,
                        "label": member.source_name.label,
                    }
                }
                if member.source_name is not None
                else {}
            ),
        }
        for member in lineage
    ]


def warnings_from_json(stored: Any) -> tuple[Mapping[str, Any], ...]:
    """The warnings a stored lineage row holds beside its members: each JSON
    object of `stored`, a list. Anything else reads as no warnings, logged."""
    if not isinstance(stored, list):
        logger.error(
            "stored lineage warnings are a %s, not a list; read as none", type(stored).__name__
        )
        return ()
    return tuple(dict(entry) for entry in stored if isinstance(entry, Mapping))


class CardLineageDecodeError(ValueError):
    """A stored card lineage that does not decode as `CardLineage.members_json`
    wrote it."""


def lineage_from_json(members: Any) -> Lineage:
    """The `Lineage` `CardLineage.members_json` wrote, each version result restated in the
    shape `parse_retrieved` reads (`with_dataset_ref`). A card's and a turn's stored
    lineage both decode here, whether or not their conversation's load converted it.

    Raises:
        CardLineageDecodeError: `members` is not that shape.
    """
    if not isinstance(members, list) or not members:
        raise CardLineageDecodeError("stored lineage members are not a non-empty list")
    try:
        return tuple(
            ProvenanceInput(
                member["spec_id"],
                member["content_version"],
                _stored_manifest(member["manifest"]),
                requested
                if isinstance(requested := member.get("requested_spec_id"), str)
                else None,
                _stored_source_name(member.get("source_name")),
            )
            for member in members
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CardLineageDecodeError(f"stored lineage members do not decode: {exc!r}") from exc


def _stored_manifest(stored: object) -> dict[str, Any]:
    """The `get_data` result a stored lineage member holds (`with_dataset_ref`).

    Raises:
        TypeError: `stored` is not a mapping.
    """
    if not isinstance(stored, Mapping):
        raise TypeError(f"the manifest is a {type(stored).__name__}, not a mapping")
    return with_dataset_ref(stored)


def _stored_source_name(stored: object) -> SourceName | None:
    """The `SourceName` a stored lineage member holds, `None` for a member stored
    without one."""
    match stored:
        case {"ref": str(ref), "label": str(label)} if ref and label:
            return SourceName(ref=ref, label=label)
    return None


class CardLineages(Protocol):
    """The lineages stored with a conversation's cards
    (`harness.turn.conversation.store.store.StudioStore`)."""

    async def card_lineage(
        self,
        principal: str,
        conversation_id: str,
        *,
        component_id: str | None = None,
        frame: _FrameKey | None = None,
    ) -> CardLineage | None:
        """The stored lineage of card `component_id`, else of a card drawn
        from `frame`, else of a card whose write named `frame`; `None` when
        none is stored or none decodes."""
        ...


class ProvenanceStore:
    """Frame lineages, keyed by conversation and `(spec_id, content_version)`."""

    def __init__(self) -> None:
        self._by_conversation: OrderedDict[str, OrderedDict[_FrameKey, _Entry]] = OrderedDict()
        # Keys dropped by either eviction path, most-recent last, itself
        # capped so it cannot become the unbounded structure this store
        # exists to avoid. Lets `was_evicted` tell a caller "this lineage
        # was here and got dropped" apart from "this was never written" --
        # a distinction `get`'s bare `None` cannot carry without changing
        # its return type for every caller.
        self._evicted: OrderedDict[tuple[str, _FrameKey], None] = OrderedDict()
        # Bumped by every store of an entry under a key (`held`).
        self._generations = 0
        # Per conversation with a running segment that names frames, each
        # such segment's token and the keys it keeps (`keep`).
        self._kept: dict[str, dict[int, frozenset[_FrameKey]]] = {}
        # The last token `segment_token` handed out.
        self._segments = 0

    def put(
        self,
        *,
        conversation: str,
        spec_id: str | None,
        content_version: str | None,
        manifest: dict[str, Any],
    ) -> None:
        """Store `manifest` as the one-input lineage of the retrieval frame it was minted for."""
        self._store(
            conversation=conversation,
            key=(spec_id, content_version),
            entry=_Entry((ProvenanceInput(spec_id, content_version, manifest),)),
        )

    def put_retrieval(
        self,
        *,
        conversation: str,
        manifest: dict[str, Any],
        requested_spec_id: str | None = None,
    ) -> dict[str, str | None]:
        """Store a successful `get_data` result's manifest as the lineage of its
        frame, with the spec_id the call asked for (`requested_spec_id`), and
        return the pair the frame is described and drawn by
        (`ProvenanceInput.served_ref`).

        The lineage is keyed by `retrieval_frame_ref`, the pair later steps name
        the frame by, and also by the served pair when it differs: apis serves
        a final retrieval under that pair, and its card reads its lineage there.
        Both keys hold the one retrieval.
        """
        frame = retrieval_frame_ref(manifest)
        retrieval = ProvenanceInput(
            frame["spec_id"], frame["content_version"], manifest, requested_spec_id
        )
        served = retrieval.served_ref
        entry = _Entry((retrieval,))
        for key in dict.fromkeys(
            [
                (frame["spec_id"], frame["content_version"]),
                (served["spec_id"], served["content_version"]),
            ]
        ):
            self._store(conversation=conversation, key=key, entry=entry)
        return served

    def alias(
        self,
        *,
        conversation: str,
        spec_id: str | None,
        content_version: str | None,
        sources: Sequence[_FrameKey],
        stat_var_count: int | None = None,
        carried: Sequence[_FrameKey] = (),
        summed_reads: Mapping[_FrameKey, int] | None = None,
        warnings: Sequence[Mapping[str, Any]] = (),
        source_names: Mapping[_FrameKey, SourceName] | None = None,
    ) -> bool:
        """Write the lineage of the frame `(spec_id, content_version)` from the frames in `sources`.

        `stat_var_count` is the distinct StatVars the frame carries, as the
        step that produced it declared them (
        `analysis_mcp.summary.result.VerbResult.stat_var_count`, or `get_data`'s `stat_var_count`
        for a retrieval's own frame), or `None` when it declared none. `carried` names the
        retrievals among `sources` whose StatVars the frame carries, and `summed_reads`
        maps each of them that reaches the frame only through an analysis call that
        added up its StatVars to how many that call added
        (`harness.graph.answer._carried_parts`), so the count held with the lineage,
        and read back by `stat_var_count`, takes that retrieval's one ref as those
        StatVars (`_carried_stat_var_count`). `warnings` are the
        warnings the producing step's answer raised for the whole frame
        (`harness.pipeline.execution.outcomes.StepRecord.warnings`, such as `reporters_summed`),
        held with the lineage and read back by `warnings`. `source_names` names the source
        the search answer gave each retrieval in `sources`, kept on its member
        (`ProvenanceInput.source_name`).

        The lineage is every `sources` lineage flattened in order, with a
        retrieval that appears twice kept once. All-or-nothing: when any
        source has no lineage in the store (never written, or evicted),
        nothing is written and this returns `False`, since a lineage missing
        one of the retrievals a frame rests on would state a narrower
        provenance than the frame has. `True` means the lineage was written.
        """
        members: dict[_FrameKey, ProvenanceInput] = {}
        for source_spec_id, source_content_version in sources:
            lineage = self.get(
                conversation=conversation,
                spec_id=source_spec_id,
                content_version=source_content_version,
            )
            if lineage is None:
                return False
            named = (source_names or {}).get((source_spec_id, source_content_version))
            if named is not None and len(lineage) == 1:
                lineage = (replace(lineage[0], source_name=named),)
            for member in lineage:
                members.setdefault((member.spec_id, member.content_version), member)
        if not members:
            return False
        if stat_var_count:
            stat_var_count = _carried_stat_var_count(
                stat_var_count,
                [members[key] for key in dict.fromkeys(carried) if key in members],
                summed_reads=summed_reads or {},
            )
        self._store(
            conversation=conversation,
            key=(spec_id, content_version),
            entry=_Entry(tuple(members.values()), stat_var_count, tuple(warnings)),
        )
        return True

    def restore(self, *, conversation: str, card: CardLineage) -> None:
        """Put a stored card's lineage back under its frame, and under the
        frame its write named, wherever the store holds none."""
        for key in dict.fromkeys(key for key in (card.frame, card.requested) if key is not None):
            self.restore_frame(
                conversation=conversation,
                frame=key,
                lineage=card.lineage,
                stat_var_count=card.stat_var_count,
                warnings=card.warnings,
            )

    def restore_frame(
        self,
        *,
        conversation: str,
        frame: _FrameKey,
        lineage: Lineage,
        stat_var_count: int | None = None,
        warnings: Sequence[Mapping[str, Any]] = (),
        overwrite: bool = False,
    ) -> int | None:
        """Put a stored `lineage`, with the count and warnings stored beside it, back under
        `frame` when the store holds none there, or over the entry it holds
        when `overwrite`, and return the generation it was stored at (`held`).
        `None` when the store already held an entry for `frame` and kept it."""
        if not overwrite and self._entry(conversation, frame) is not None:
            return None
        self._store(
            conversation=conversation,
            key=frame,
            entry=_Entry(lineage, stat_var_count, tuple(warnings)),
        )
        return self._generations

    def segment_token(self) -> int:
        """A token for a segment starting now, unlike every token handed out
        before, which the segment keeps frames under (`keep`)."""
        self._segments += 1
        return self._segments

    def keep(self, *, conversation: str, keys: Sequence[_FrameKey], token: int) -> None:
        """Hold `keys`, the frames the conversation's running segment of
        `token` names, outside the per-conversation bound, in place of the
        keys that segment held before: the bound counts only entries no
        running segment keeps, and eviction past it drops the least recently
        used of those, so the bucket holds at most the bound plus the kept
        keys. Each segment's keys are its own, and an empty `keys` removes
        them; another segment's keep or release leaves them.

        A paused turn has no running segment, so its frames are evictable
        while it waits: its rows hold their lineage, and the segment that
        resumes it restores them (`harness.turn.store.TurnStore.restore_frame_lineage`).

        `_kept` holds an entry only for a segment that keeps frames, which
        `release` removes when the segment ends, and a conversation dropped
        past `_MAX_CONVERSATIONS` drops its entries. The turn's tool budgets
        (`harness.turn.slots.budgets.BUDGETS`) bound each segment's keys, so the
        store stays bounded."""
        if keys:
            self._kept.setdefault(conversation, {})[token] = frozenset(keys)
        else:
            self.release(conversation=conversation, token=token)

    def release(self, *, conversation: str, token: int) -> None:
        """End the keep of the segment of `token`: the frames no other running
        segment keeps count against the per-conversation bound again."""
        segments = self._kept.get(conversation)
        if segments is None:
            return
        segments.pop(token, None)
        if not segments:
            del self._kept[conversation]

    def _store(self, *, conversation: str, key: _FrameKey, entry: _Entry) -> None:
        bucket = self._by_conversation.get(conversation)
        if bucket is None:
            bucket = OrderedDict()
            self._by_conversation[conversation] = bucket
            while len(self._by_conversation) > _MAX_CONVERSATIONS:
                evicted_id, evicted_bucket = self._by_conversation.popitem(last=False)
                self._kept.pop(evicted_id, None)
                for evicted_key in evicted_bucket:
                    self._record_eviction(evicted_id, evicted_key)
                logger.warning(
                    "provenance: dropped conversation %r (%d frame(s)) past the "
                    "%d-conversation bound",
                    evicted_id,
                    len(evicted_bucket),
                    _MAX_CONVERSATIONS,
                )
        else:
            self._by_conversation.move_to_end(conversation)
        self._generations += 1
        bucket[key] = replace(entry, generation=self._generations)
        bucket.move_to_end(key)
        if len(bucket) <= _MAX_MANIFESTS_PER_CONVERSATION:
            return
        # The kept keys, each segment's few, joined only when over the bound.
        kept: set[_FrameKey] = set().union(*self._kept.get(conversation, {}).values())
        others = [held for held in bucket if held not in kept]
        while len(others) > _MAX_MANIFESTS_PER_CONVERSATION:
            evicted_key = others.pop(0)
            del bucket[evicted_key]
            self._record_eviction(conversation, evicted_key)
            logger.warning(
                "provenance: dropped frame %r for conversation %r past the "
                "%d-per-conversation bound",
                evicted_key,
                conversation,
                _MAX_MANIFESTS_PER_CONVERSATION,
            )

    def get(
        self, *, conversation: str, spec_id: str | None, content_version: str | None
    ) -> Lineage | None:
        entry = self._entry(conversation, (spec_id, content_version))
        return entry.lineage if entry is not None else None

    def stat_var_count(
        self, *, conversation: str, spec_id: str | None, content_version: str | None
    ) -> int | None:
        """The distinct StatVars the frame `(spec_id, content_version)` carries,
        as `alias` recorded them. `None` for a frame the store does not hold
        and for one written without a count: a retrieval's own frame that
        `put` wrote and no `alias` has counted, whose StatVars are the ones
        its manifest resolved or summed."""
        entry = self._entry(conversation, (spec_id, content_version))
        return entry.stat_var_count if entry is not None else None

    def warnings(
        self, *, conversation: str, spec_id: str | None, content_version: str | None
    ) -> tuple[Mapping[str, Any], ...]:
        """The warnings the step that produced the frame `(spec_id, content_version)`
        raised, each `{code, severity, message}`, as `alias`
        or a restore stored them. Empty for a frame the store does not hold,
        one written by `put` or `put_retrieval`, and one whose step raised
        none."""
        entry = self._entry(conversation, (spec_id, content_version))
        return entry.warnings if entry is not None else ()

    def last_generation(self) -> int:
        """The generation the store's most recent store of an entry was given
        (`held`); every later store gives a greater one."""
        return self._generations

    def drop(self, *, conversation: str, spec_id: str | None, content_version: str | None) -> None:
        """Forget the lineage held for the frame `(spec_id, content_version)`,
        if any: a frame the caller knows has no lineage it can vouch for."""
        bucket = self._by_conversation.get(conversation)
        if bucket is not None:
            bucket.pop((spec_id, content_version), None)

    def held(
        self, *, conversation: str, spec_id: str | None, content_version: str | None
    ) -> tuple[Lineage, int | None, tuple[Mapping[str, Any], ...], int] | None:
        """The lineage, count (`stat_var_count`), warnings (`warnings`) and
        generation held for the
        frame `(spec_id, content_version)`, read from one entry, or `None` for
        a frame the store does not hold. The generation is a number that
        changes whenever the entry is stored again (`put`, `put_retrieval`,
        `alias`, `restore`, `restore_frame`) and stays the same while it is
        unchanged, whatever objects `get` hands out."""
        entry = self._entry(conversation, (spec_id, content_version))
        if entry is None:
            return None
        return entry.lineage, entry.stat_var_count, entry.warnings, entry.generation

    def _entry(self, conversation: str, key: _FrameKey) -> _Entry | None:
        """The entry held for `key`, marked most recently used."""
        bucket = self._by_conversation.get(conversation)
        if bucket is None:
            return None
        self._by_conversation.move_to_end(conversation)
        entry = bucket.get(key)
        if entry is not None:
            bucket.move_to_end(key)
        return entry

    def was_evicted(
        self, *, conversation: str, spec_id: str | None, content_version: str | None
    ) -> bool:
        """True if this key was written and later dropped by one of the two
        bounds, as opposed to never written at all. A caller that gets
        `None` from `get` and wants to tell "no such lineage" apart from
        "this store discarded it under pressure" checks here."""
        return (conversation, (spec_id, content_version)) in self._evicted

    def _record_eviction(self, conversation: str, key: _FrameKey) -> None:
        record = (conversation, key)
        self._evicted[record] = None
        self._evicted.move_to_end(record)
        while len(self._evicted) > _MAX_MANIFESTS_PER_CONVERSATION:
            self._evicted.popitem(last=False)


def retrieval_frame_ref(result: Mapping[str, Any]) -> dict[str, str | None]:
    """The frame reference a successful `get_data` result states beside its manifest.

    The manifest's own `{spec_id, content_version}` names apis' materialisation.
    A frame minted with extra columns is held under a `content_version` of its own
    (`common.materialisation.frame_name.frame_ref_for`), so a retrieval's lineage is
    keyed by `frame_ref`, the reference every later step and `ProvenanceStore.alias`
    name it by, as well as by the manifest's pair (`ProvenanceStore.put_retrieval`).
    A member the result does not state is `None`.
    """
    ref = result.get("frame_ref")
    if not isinstance(ref, Mapping):
        ref = {}
    return {"spec_id": ref.get("spec_id"), "content_version": ref.get("content_version")}


def served_frame_ref(manifest: Mapping[str, Any]) -> dict[str, str | None]:
    """The `{spec_id, content_version}` dfo-apis serves a retrieval's version under:
    the version's dataset and id (`Retrieved.version_ref`).

    Raises:
        RetrievedError: If `manifest` is not a version result. Every stored lineage
            holds version results once its conversation loads
            (`harness.turn.conversation.store.convert`).
    """
    served = parse_retrieved(manifest).version_ref
    return {"spec_id": served.spec_id, "content_version": served.content_version}


def merged_manifest(lineage: Lineage) -> dict[str, Any]:
    """Fold the version results of a lineage into the one dict the card's wire shapes
    read (`harness.studio.clients.summaries`), claiming only what a version states:

    - `citation.sources`: each version's sources, one per ref, in lineage order. A
      retrieval whose search answer named its source (`ProvenanceInput.source_name`),
      and whose version was built from that one source alone (`version.trace.sources`)
      and cites one source, names it by the answer: its node as `ref` and the answer's
      `label`, with the citation's licence. Any other version names its cited sources
      (`version.citation`), each with its name as `label` and `ref`. Each source's
      `licence` is its `license`.
    - `citation.text`: the distinct citation texts (`Retrieved.citation_text`, or the
      answer's `label` for a source named by the answer), in lineage order, joined
      with "; ".
    - `coverage.window.end_year`: the earliest last year a version covers, since a
      derived result cannot extend past the least-covered input. Absent when any
      version states none.
    - `warnings`: every version's warnings, each tagged, when the lineage holds more
      than one retrieval, with the `spec_id` of the retrieval it came from.

    Raises:
        RetrievedError: If a member's manifest is not a version result.
    """
    citation_texts: list[str] = []
    sources: dict[str, dict[str, Any]] = {}
    warnings: list[dict[str, Any]] = []
    end_years: list[int | None] = []
    for member in lineage:
        retrieved = parse_retrieved(member.manifest)
        version = retrieved.version
        named = member.source_name
        built = [one.source for one in version.trace.sources]
        if named is not None and built == [named.ref] and len(version.citation) == 1:
            text = named.label
        else:
            named, text = None, retrieved.citation_text
        if text and text not in citation_texts:
            citation_texts.append(text)
        if named is not None:
            sources.setdefault(
                named.ref,
                {"ref": named.ref, "label": named.label, "license": version.citation[0].licence},
            )
        else:
            for cited in version.citation:
                if cited.source:
                    sources.setdefault(
                        cited.source,
                        {"ref": cited.source, "label": cited.source, "license": cited.licence},
                    )
        for warning in version.warnings:
            tagged = dict(warning)
            if len(lineage) > 1 and member.spec_id is not None:
                tagged["spec_id"] = member.spec_id
            if tagged not in warnings:
                warnings.append(tagged)
        end_years.append(version.coverage.end)
    merged: dict[str, Any] = {
        "citation": {"text": "; ".join(citation_texts), "sources": list(sources.values())},
        "warnings": warnings,
    }
    known_years = [year for year in end_years if year is not None]
    if known_years and len(known_years) == len(end_years):
        merged["coverage"] = {"window": {"end_year": min(known_years)}}
    return merged


def _carried_stat_var_count(
    declared: int,
    carried: Sequence[ProvenanceInput],
    *,
    summed_reads: Mapping[_FrameKey, int],
) -> int:
    """The distinct StatVars a frame carries, a retrieval an analysis call added up
    (`summed_reads`) counted as the StatVars the call added. A version result names
    none of the StatVars under a ref, so two such retrievals cannot be shown disjoint:
    the count is `declared` or the largest of them, whichever is greater, and never
    overstates."""
    return max(
        (
            declared,
            *(
                count
                for member in carried
                if (count := summed_reads.get((member.spec_id, member.content_version))) is not None
            ),
        )
    )


def retrieval_date(result: Mapping[str, Any]) -> date | None:
    """The date the data of a `get_data` result was retrieved, `None` where it is not known
    (`harness.pipeline.surface.retrieved.Retrieved.data_date`).

    Raises:
        RetrievedError: If `result` is not a version result.
    """
    return parse_retrieved(result).data_date


def retrieval_stat_var_count(lineage: Lineage) -> int | None:
    """The StatVars the frame of a one-retrieval `lineage` carries, as its version result
    states (`Retrieved.stat_var_count`). `None` for a lineage of several retrievals.

    Raises:
        RetrievedError: If the one member's manifest is not a version result.
    """
    if len(lineage) != 1:
        return None
    return parse_retrieved(lineage[0].manifest).stat_var_count


def lineage_retrieval_date(lineage: Lineage) -> date | None:
    """The oldest `retrieval_date` of the retrievals `lineage` rests on, since a frame
    derived from several is only as fresh as its stalest input. `None` where that of any
    of them is not known.

    Raises:
        RetrievedError: If a member's manifest is not a version result.
    """
    dates = [retrieval_date(member.manifest) for member in lineage]
    known = [day for day in dates if day is not None]
    return min(known) if len(known) == len(dates) else None


__all__ = [
    "CARD_FRAME_KEY",
    "CARD_LINEAGE_KEY",
    "CardLineage",
    "CardLineageDecodeError",
    "CardLineages",
    "Lineage",
    "ProvenanceInput",
    "ProvenanceStore",
    "lineage_from_json",
    "lineage_retrieval_date",
    "merged_manifest",
    "retrieval_stat_var_count",
]
