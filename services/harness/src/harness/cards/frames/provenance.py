"""The in-process store of each frame's *lineage*: the retrievals it rests on, in order. A card's
citation, sources, warnings and freshness are built from it, and a card whose frame has none is
withheld.

It is bounded by LRU caps, since nothing in this process observes a conversation ending. What it
loses, or another instance recorded, is put back from the lineage stored with each card and with
each open turn. A frame that no card was drawn from and no open turn names has no stored lineage.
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

# The ceiling on entries outside the keys a running segment keeps (`ProvenanceStore.keep`).
_MAX_MANIFESTS_PER_CONVERSATION = 64

# The bound that matters, since a conversation rarely has more than a handful of frames waiting.
_MAX_CONVERSATIONS = 256

_FrameKey = tuple[str | None, str | None]


@dataclass(frozen=True, slots=True)
class BothSidesVerb:
    """A verb whose result has the StatVars of both frames it reads.

    `second_frame` is absent from a step whose two sides read one frame. `writes_own_stat_var` is
    for a verb that writes every row under `dcid:<its spec_id>`, a ref no graph node describes,
    which stands for the StatVars under both sides.
    """

    second_frame: str
    writes_own_stat_var: bool = False


BOTH_SIDES_VERBS: Mapping[str, BothSidesVerb] = {
    "compare": BothSidesVerb(second_frame="right_frame_ref", writes_own_stat_var=True),
    "join": BothSidesVerb(second_frame="right_frame_ref"),
    "sum_of": BothSidesVerb(second_frame="right_frame_ref", writes_own_stat_var=True),
    "quotient_of": BothSidesVerb(second_frame="denominator_frame_ref", writes_own_stat_var=True),
    "share_of": BothSidesVerb(second_frame="denominator_frame_ref", writes_own_stat_var=True),
}


@dataclass(frozen=True, slots=True)
class SourceName:
    """The source a search answer named for a retrieval."""

    ref: str
    label: str


@dataclass(frozen=True, slots=True)
class ProvenanceInput:
    """One retrieval a frame rests on. `requested_spec_id` is the one its `get_data` call asked for,
    since a retrieval over a `scope` is served under another. It and `source_name` are None when
    unknown, as in an older stored lineage.
    """

    spec_id: str | None
    content_version: str | None
    manifest: dict[str, Any]
    requested_spec_id: str | None = None
    source_name: SourceName | None = None

    @property
    def served_ref(self) -> dict[str, str | None]:
        """The pair dfo-apis serves this retrieval's version under. The frame key can differ, as for
        a frame read with its places' types, and the version routes do not serve that key. Raises
        `RetrievedError` if the manifest is not a version result.
        """
        return served_frame_ref(self.manifest)


# In workflow order, and never empty.
type Lineage = tuple[ProvenanceInput, ...]


@dataclass(frozen=True, slots=True)
class _Entry:
    """What the store holds for one frame: its lineage, the distinct
    StatVars the frame carries when its producing step declared a count, and
    the warnings that step's answer raised (`ProvenanceStore.warnings`)."""

    lineage: Lineage
    stat_var_count: int | None = None
    warnings: tuple[Mapping[str, Any], ...] = ()
    # The store's write counter when this entry was stored.
    generation: int = 0


# The `write_component` outcome key of a drawn card's `CardLineage`, taken off before anything else
# reads the outcome.
CARD_LINEAGE_KEY = "card_lineage"

# The `write_component` argument of a caller that already read a revised card's stored intent, so
# the executor need not read it again. Taken off before the call is sent.
CARD_FRAME_KEY = "card_frame_ref"


@dataclass(frozen=True, slots=True)
class CardLineage:
    """`frame` is the one the platform's resolved revision names. `requested` is the one the write
    named, when that is another pair, as for a rolling card written on a replayed frame.
    """

    component_id: str
    frame: _FrameKey
    lineage: Lineage
    stat_var_count: int | None = None
    requested: _FrameKey | None = None
    warnings: tuple[Mapping[str, Any], ...] = ()

    def members_json(self) -> list[dict[str, Any]]:
        return lineage_json(self.lineage)


def lineage_json(lineage: Lineage) -> list[dict[str, Any]]:
    """`lineage` as a stored lineage row has it. Must match `lineage_from_json`."""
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
    """The warnings a stored lineage row has. Anything but a list reads as none, logged."""
    if not isinstance(stored, list):
        logger.error(
            "stored lineage warnings are a %s, not a list; read as none", type(stored).__name__
        )
        return ()
    return tuple(dict(entry) for entry in stored if isinstance(entry, Mapping))


class CardLineageDecodeError(ValueError):
    """A stored card lineage that does not decode."""


def lineage_from_json(members: Any) -> Lineage:
    """The `Lineage` that `lineage_json` wrote, with older version results restated in the shape
    `parse_retrieved` reads. Raises `CardLineageDecodeError` on any other shape.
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
    if not isinstance(stored, Mapping):
        raise TypeError(f"the manifest is a {type(stored).__name__}, not a mapping")
    return with_dataset_ref(stored)


def _stored_source_name(stored: object) -> SourceName | None:
    match stored:
        case {"ref": str(ref), "label": str(label)} if ref and label:
            return SourceName(ref=ref, label=label)
    return None


class CardLineages(Protocol):
    """The lineages stored with a conversation's cards."""

    async def card_lineage(
        self,
        principal: str,
        conversation_id: str,
        *,
        component_id: str | None = None,
        frame: _FrameKey | None = None,
    ) -> CardLineage | None:
        """The stored lineage of card `component_id`, else of a card drawn from `frame`, else of a
        card whose write named `frame`. None also when none decodes.
        """
        ...


class ProvenanceStore:
    def __init__(self) -> None:
        self._by_conversation: OrderedDict[str, OrderedDict[_FrameKey, _Entry]] = OrderedDict()
        # Keys dropped by either eviction path, capped so that it stays bounded itself.
        # `was_evicted` uses it to tell a dropped lineage from one never written.
        self._evicted: OrderedDict[tuple[str, _FrameKey], None] = OrderedDict()
        self._generations = 0
        # Per conversation, each running segment's token and the keys it keeps.
        self._kept: dict[str, dict[int, frozenset[_FrameKey]]] = {}
        self._segments = 0

    def put(
        self,
        *,
        conversation: str,
        spec_id: str | None,
        content_version: str | None,
        manifest: dict[str, Any],
    ) -> None:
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
        """Stored under two keys where they differ: the pair later steps name the frame by, and the
        pair apis serves it under, where its card reads the lineage. Returns the served pair.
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
        """Write a frame's lineage from the frames in `sources`, and return whether it was written.

        It is all or nothing: when any source has no lineage in the store, nothing is written, since
        a lineage missing a retrieval would state a narrower provenance than the frame has.

        `stat_var_count` is what the producing step declared. `summed_reads` maps each of `carried`
        that an analysis call added up to the StatVars it added, since one ref then stands for them
        all.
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
        """Put a stored card's lineage back under its frame and the frame its write named, where
        missing.
        """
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
        """Put a stored `lineage` back under `frame` and return its generation. None when the store
        already had an entry and, without `overwrite`, kept it.
        """
        if not overwrite and self._entry(conversation, frame) is not None:
            return None
        self._store(
            conversation=conversation,
            key=frame,
            entry=_Entry(lineage, stat_var_count, tuple(warnings)),
        )
        return self._generations

    def segment_token(self) -> int:
        """A token unlike every one handed out before, for a segment starting now."""
        self._segments += 1
        return self._segments

    def keep(self, *, conversation: str, keys: Sequence[_FrameKey], token: int) -> None:
        """Keep the frames the running segment of `token` names outside the per-conversation bound,
        in place of those it kept before. The turn's tool budgets bound how many that is.

        A paused turn has no running segment, so its frames are evictable while it waits. Its stored
        rows have their lineage, and the segment that resumes it restores them.
        """
        if keys:
            self._kept.setdefault(conversation, {})[token] = frozenset(keys)
        else:
            self.release(conversation=conversation, token=token)

    def release(self, *, conversation: str, token: int) -> None:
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
        # Joined only when over the bound.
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
        """The distinct StatVars the frame has, as `alias` recorded them. None for a frame written
        without a count, whose StatVars are those its manifest resolved.
        """
        entry = self._entry(conversation, (spec_id, content_version))
        return entry.stat_var_count if entry is not None else None

    def warnings(
        self, *, conversation: str, spec_id: str | None, content_version: str | None
    ) -> tuple[Mapping[str, Any], ...]:
        """The warnings the step that produced the frame raised, empty for an unknown frame."""
        entry = self._entry(conversation, (spec_id, content_version))
        return entry.warnings if entry is not None else ()

    def last_generation(self) -> int:
        return self._generations

    def drop(self, *, conversation: str, spec_id: str | None, content_version: str | None) -> None:
        """Forget a frame's lineage, for a caller that cannot vouch for it."""
        bucket = self._by_conversation.get(conversation)
        if bucket is not None:
            bucket.pop((spec_id, content_version), None)

    def held(
        self, *, conversation: str, spec_id: str | None, content_version: str | None
    ) -> tuple[Lineage, int | None, tuple[Mapping[str, Any], ...], int] | None:
        """The lineage, count, warnings and generation of a frame, read from one entry. The
        generation changes whenever the entry is stored again, whatever objects `get` hands out.
        """
        entry = self._entry(conversation, (spec_id, content_version))
        if entry is None:
            return None
        return entry.lineage, entry.stat_var_count, entry.warnings, entry.generation

    def _entry(self, conversation: str, key: _FrameKey) -> _Entry | None:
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
        """Whether this key was written and later dropped by a bound, as opposed to never written."""
        return (conversation, (spec_id, content_version)) in self._evicted

    def _record_eviction(self, conversation: str, key: _FrameKey) -> None:
        record = (conversation, key)
        self._evicted[record] = None
        self._evicted.move_to_end(record)
        while len(self._evicted) > _MAX_MANIFESTS_PER_CONVERSATION:
            self._evicted.popitem(last=False)


def retrieval_frame_ref(result: Mapping[str, Any]) -> dict[str, str | None]:
    """The frame reference a `get_data` result states beside its manifest, by which later steps name
    it. A frame minted with extra columns has another `content_version` than the manifest's.
    """
    ref = result.get("frame_ref")
    if not isinstance(ref, Mapping):
        ref = {}
    return {"spec_id": ref.get("spec_id"), "content_version": ref.get("content_version")}


def served_frame_ref(manifest: Mapping[str, Any]) -> dict[str, str | None]:
    """Raises `RetrievedError` if `manifest` is not a version result."""
    served = parse_retrieved(manifest).version_ref
    return {"spec_id": served.spec_id, "content_version": served.content_version}


def merged_manifest(lineage: Lineage) -> dict[str, Any]:
    """Fold a lineage's version results into the dict the card's wire shapes read, claiming only
    what a version states.

    A source is named by the search answer only when the version was built from that source alone
    and cites one source. `coverage.window.end_year` is the earliest last year, since a derived
    result cannot extend past its least-covered input, and is absent when any version states none.
    Raises `RetrievedError` for a member that is not a version result.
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
    """The distinct StatVars a frame has, never overstated: `declared`, or the largest of its
    added-up retrievals when greater, since a version result cannot show two of them disjoint.
    """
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
    """None when unknown. Raises `RetrievedError` if `result` is not a version result."""
    return parse_retrieved(result).data_date


def retrieval_stat_var_count(lineage: Lineage) -> int | None:
    """None for several retrievals. Raises `RetrievedError` if the manifest is not a version result."""
    if len(lineage) != 1:
        return None
    return parse_retrieved(lineage[0].manifest).stat_var_count


def lineage_retrieval_date(lineage: Lineage) -> date | None:
    """The oldest retrieval date, since a derived frame is only as fresh as its stalest input. None
    where any is not known. Raises `RetrievedError` for a member that is not a version result.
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
