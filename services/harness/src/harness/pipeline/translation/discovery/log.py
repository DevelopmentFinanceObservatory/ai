from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Final, Literal, NamedTuple
from weakref import WeakValueDictionary

from common.apis.identity_view import is_version_2
from common.mcp.search_gap import Gap, part_gap
from data_mcp.definitions.edits import IdentityUnusable, caller_definition
from data_mcp.definitions.identity import IdentityMismatch
from pydantic import Field, ValidationError

from harness.pipeline.evidence.entities import (
    bound_refs_of,
    open_axes_for,
    own_parties,
)
from harness.pipeline.translation.discovery.describe import requirement_revision
from harness.pipeline.translation.discovery.search import requirement_open_roles
from harness.pipeline.translation.referral import (
    WithheldSource,
    closing_group,
    dropped_scope,
    kept_scope_repair,
    scope_repair,
)
from harness.plan.model.plan import Plan, authored, frame_shapes, plan_origins
from harness.plan.model.requirements import (
    AggregateRequirement,
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    FilterRequirement,
    QuotientRequirement,
    RankRequirement,
    ShareOfRequirement,
    inputs_of,
    keeps_years_alone,
    side_entities,
)
from harness.plan.search.envelope import DiscoveryStatus, PartWarning
from harness.plan.state.slot import SessionState, Slot
from harness.plan.terms.parties import FlowSide, flow_side, party_role
from harness.plan.terms.records import (
    AmbiguousEntityReading,
    AmbiguousSourceReading,
    GroupBy,
    Identifier,
    ResolvedSourceMention,
    SpecId,
    StrictModel,
    warn_left_out,
)
from harness.plan.terms.workflow import BoundEntity, LeftOutNode, ResolvedGroup, SelectedSource

logger = logging.getLogger(__name__)

# Session-scoped, so what one revision discovered stays known to a later one.
DISCOVERY_STATE_KEY = "translator:discovery"
DISCOVERY_SLOT: Final[Slot[str | Mapping[str, Any] | None, Mapping[str, Any]]] = Slot(
    DISCOVERY_STATE_KEY
)

DISCOVERY_LOCK_TOKEN_KEY = "translator:discovery_lock_token"
DISCOVERY_LOCK_TOKEN_SLOT: Final[Slot[str | None, str]] = Slot(DISCOVERY_LOCK_TOKEN_KEY)

# Weak, so a session's lock is collected once no call has it; a waiter keeps its lock alive through
# `async with`.
_LOCKS: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

# The answers of the translator's search a pin may be honoured from. A `no_data` answer's nearest
# real series are offered instead of the ask, not as it, so a pin among them is not the source that
# search found.
PIN_HONOURING = frozenset({DiscoveryStatus.DEFINITE, DiscoveryStatus.CANDIDATES})


# Any other tool's record adds a fact to a source another record has the wording of.
_ROW_TOOLS = frozenset({"search", "pin", "resolve", "left_out"})


class RecordedRows(StrictModel):
    """What one discovery call recorded of a source's wording: the entity rows
    Search bound for the call's words (`SelectedSource.bound_refs`), the source
    mentions it confirmed (`SelectedSource.resolved_sources`), the graph refs
    the names it resolved map to (`SelectedSource.entity_refs`), and the graph nodes
    of the members a sum leaves out (`SelectedSource.left_out_nodes`)."""

    bound_refs: tuple[BoundEntity, ...] = ()
    resolved_sources: tuple[ResolvedSourceMention, ...] = ()
    entity_refs: dict[str, str] = Field(default_factory=dict)
    left_out_nodes: tuple[LeftOutNode, ...] = Field(default=(), exclude_if=lambda nodes: not nodes)


class DiscoveryRecord(StrictModel):
    """One discovery call: what it asked about and what came back.

    `revision` is the `plan_revision` of the draft the call served, which is
    what scopes `calls` and `DISCOVERY_CALL_BUDGET` to one revision of the
    plan. `requirement_key` is the same call's requirement's own
    `requirement_revision`, which is what scopes `selectable`,
    `candidates_for`, `pinnable_for` and `nearest_for` instead -- unlike `revision`, it does
    not change when a different requirement or a decision is edited, only
    when this requirement's own searched content or pin does. Both are
    carried because they answer different questions: `revision` bounds cost
    for the whole plan revision, `requirement_key` says whether a past
    answer still speaks to the requirement as it stands now. `variable_sent`
    is the phrase actually sent, the requirement's own `measure`. `reason`
    is a `no_data` answer's own
    closed reason code (`harness.plan.search.envelope.DiscoveryOutcome.reason`), `None`
    for every other status, and `gap` why that answer has no series
    (`harness.plan.search.answer.answered_gap`). `warnings` are every warning the answer carried,
    and `blocked_by` the codes among them under which `search` dropped part
    of the ask, and `stated_choice_not_applied` for a definite answer that left
    out a choice the requirement's words state; a record with any is never
    selectable. `transport_failed`
    marks a call whose deadline elapsed before `data-mcp` answered at all:
    `status` stays `None` on such a record, same as a `describe` call's own
    record, so a dedicated field is what tells the two apart rather than
    overloading `status`'s absence to mean two different things.

    `id` and `sequence` exist for the persisted log, not for a record's own
    meaning: `id` is this record's key in `save_log`'s dict, minted once at
    construction so two records never collide there; `sequence` is this
    record's position in append order, assigned by `DiscoveryLog.with_record`
    from the log it is appended to, not by the caller constructing the
    record. `load_log` sorts by `sequence` to rebuild `records` in append
    order after a union of several calls' own snapshots, which does not
    otherwise carry that order.

    `tool == "pin"` records a pin honoured with no `search` call
    (`_source_from_resolve_pin`): a requirement pinning a dataset the planner
    was shown, or one whose identity is on record over the requirement's
    period. Like a `describe` record, it spends neither budget
    (`calls`/`requirement_calls` count only `search`). It carries
    `status == DEFINITE` and one `spec_ids` entry. A `pin` record with no
    `status` and one `spec_ids` entry records the pin's source read and set
    aside, because it holds closed the side the requirement's `across` asks for every member of,
    or leaves open the side an entity the requirement names sits on: no
    retrieval may take it, and the sources the fresh search finds in its
    place are offered only when they keep its scope or, for a closed `across`
    side, a reader reads that side per member (`DiscoveryLog.scope_kept`).

    `tool == "resolve"` records the graph resolve of the requirement's
    entity names that match no label of its one `spec_ids` source
    (`resolve_entity_refs`), which spends no budget either; the refs it
    found are on that source's `entity_refs`. A resolve that failed, in
    transport or with an unreadable answer, is `transport_failed` too, with
    the error as its `detail`.

    `tool == "left_out"` records the graph resolve of the names a sum over the source
    leaves out (`resolve_left_out`), and fails as a `resolve` record does. The nodes it
    found are on the source's `left_out_nodes`, and `ambiguous_entities` holds each name
    that fits several.

    `tool == "code_paths"` records the read of the hierarchy above the codes
    the requirement's one `spec_ids` source names on its breakdown's code
    system (`fetch_code_paths`), which spends no budget either; the paths
    found are on that source's `code_paths`, and a failed read is
    `transport_failed` with the error as its `detail`.

    `tool == "outsiders"` is on stored logs alone, for a read of which places a set's
    total holds (`ResolvedGroup.outside`, `inside`). No call records it.

    `rows` holds, by spec_id, the wording of each source this call recorded
    (`RecordedRows`, `DiscoveryLog.with_record`): a `search` record's answer,
    the source a `pin` record honoured, or a `resolve` record's refs beside the
    rows of the source it resolved names for. `DiscoveryLog.sources` holds one
    source per requirement and spec_id, which the latest record to name the
    pair wrote, so these are what an earlier record's words bound. A record of
    any other tool, or one recording no source, holds an empty mapping, and
    one stored before the field holds `None`.
    """

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    sequence: int = 0
    revision: str
    tool: Literal["search", "describe", "pin", "resolve", "left_out", "code_paths", "outsiders"]
    requirement_id: Identifier | None = None
    requirement_key: str | None = None
    status: DiscoveryStatus | None = None
    spec_ids: tuple[SpecId, ...] = ()
    detail: str | None = None
    reason: str | None = None
    gap: Gap | None = Field(default=None, exclude_if=lambda gap: gap is None)
    variable_sent: str | None = None
    warnings: tuple[PartWarning, ...] = ()
    ambiguous_sources: tuple[AmbiguousSourceReading, ...] = ()
    ambiguous_entities: tuple[AmbiguousEntityReading, ...] = Field(
        default=(), exclude_if=lambda groups: not groups
    )
    blocked_by: tuple[str, ...] = ()
    transport_failed: bool = False
    rows: dict[SpecId, RecordedRows] | None = Field(
        default=None, exclude_if=lambda rows: rows is None
    )

    @property
    def blocked(self) -> bool:
        return bool(self.blocked_by)


def _select_definite(
    records: Sequence[DiscoveryRecord], *, pinned_spec_id: str | None
) -> DiscoveryRecord | None:
    """The latest of `records` that names the source `selectable` uses. An unqualifying record in
    between is passed over, and so is a `blocked` one: `search` answered a narrower ask than the
    requirement states.
    """
    for record in reversed(records):
        if pinned_spec_id is not None:
            if (
                record.status in PIN_HONOURING
                and not record.blocked
                and pinned_spec_id in record.spec_ids
            ):
                return record
        elif record.status is DiscoveryStatus.DEFINITE and not record.blocked:
            return record
    return None


class ScopeKept(NamedTuple):
    """The sources found in place of a pin, split into those a referral offers and those it
    withholds.
    """

    offered: tuple[SelectedSource, ...]
    withheld: tuple[WithheldSource, ...] = ()
    repair: str | None = None


def _split_by_scope(
    held: SelectedSource,
    sources: Sequence[SelectedSource],
    *,
    columns: Collection[str] | None = None,
) -> ScopeKept:
    """`sources` offered where they keep the scope of `held`, withheld where they drop it.
    `columns`, when given, are the only role columns the scope is judged on.
    """
    offered: list[SelectedSource] = []
    withheld: list[WithheldSource] = []
    for source in sources:
        if dropped := dropped_scope(held, source, columns=columns):
            withheld.append(WithheldSource(source=source, dropped=dropped))
        else:
            offered.append(source)
    return ScopeKept(offered=tuple(offered), withheld=tuple(withheld))


class _RecordedSourceDefinition(NamedTuple):
    identity: Mapping[str, Any]
    groups: tuple[ResolvedGroup, ...]
    resolved_sources: tuple[ResolvedSourceMention, ...] = ()


class DiscoveryLog(StrictModel):
    """Every discovery call a session made, and every source those calls returned.

    `sources` is keyed by requirement id, then `spec_id`: a source two
    requirements both found is kept once per requirement, each with the
    phrase that requirement searched it as.
    """

    records: tuple[DiscoveryRecord, ...] = ()
    sources: dict[str, dict[str, SelectedSource]] = Field(default_factory=dict)

    def calls(self, revision: str) -> int:
        """How many `search` calls `revision` has made. Other records add a fact to a source already
        chosen, which is no model spending the budget.
        """
        return sum(
            1 for record in self.records if record.revision == revision and record.tool == "search"
        )

    def requirement_calls(self, revision: str, requirement_id: str) -> int:
        """How many of `revision`'s `search` calls were spent on `requirement_id`. Scoped by id, not
        by key, so two requirements that search for the same content each get a share.
        """
        return sum(
            1
            for record in self.records
            if record.revision == revision
            and record.requirement_id == requirement_id
            and record.tool == "search"
        )

    def last_call_timed_out(self, revision: str, requirement_id: str | None = None) -> str | None:
        """The requirement of the revision's, or of `requirement_id`'s, most recent `search` call,
        when that call timed out.
        """
        last = next(
            (
                record
                for record in reversed(self.records)
                if record.revision == revision
                and record.tool == "search"
                and requirement_id in (None, record.requirement_id)
            ),
            None,
        )
        return last.requirement_id if last is not None and last.transport_failed else None

    def selectable(
        self,
        *,
        requirement_keys: Mapping[str, str],
        pinned: Mapping[str, str],
        across: Collection[str] = (),
    ) -> dict[str, SelectedSource]:
        """The sources a retrieval may name, one entry per requirement.

        A record counts only when its `requirement_key` matches, so what a past revision found still
        applies while the requirement's searched content and pin are unchanged. A pinned requirement
        takes only a source with the pinned `spec_id`, even if a `definite` record named a different
        one.

        A requirement in `across` is left out, and discovered again, when its source was recorded
        without open entity axes: `requirement_revision` is the same with and without an `across`
        that opens no role, so the key cannot tell the two apart.
        """
        by_requirement: dict[str, list[DiscoveryRecord]] = {}
        for record in self.records:
            if record.requirement_id is None:
                continue
            key = requirement_keys.get(record.requirement_id)
            if key is not None and record.requirement_key == key:
                by_requirement.setdefault(record.requirement_id, []).append(record)

        result: dict[str, SelectedSource] = {}
        for requirement_id, records in by_requirement.items():
            pinned_spec_id = pinned.get(requirement_id)
            record = _select_definite(records, pinned_spec_id=pinned_spec_id)
            if record is None:
                continue
            if pinned_spec_id is not None:
                spec_id = pinned_spec_id
            else:
                (spec_id,) = record.spec_ids
            source = self._keyed(requirement_id, record.requirement_key, spec_id)
            if requirement_id in across and source.open_entity_axes is None:
                continue
            result[requirement_id] = source
        return result

    def candidates_for(
        self, requirement_key: str, requirement_id: str
    ) -> tuple[SelectedSource, ...]:
        for record in reversed(self.records):
            if (
                record.requirement_key == requirement_key
                and record.requirement_id == requirement_id
                and record.status is DiscoveryStatus.CANDIDATES
            ):
                found = self.sources.get(requirement_id, {})
                return tuple(found[spec_id] for spec_id in record.spec_ids)
        return ()

    def pinnable_for(self, requirement_key: str, requirement_id: str) -> tuple[SelectedSource, ...]:
        """The sources the latest unblocked answer a pin may be taken from returned, a `definite`
        answer's one as well as a `candidates` answer's several.
        """
        for record in reversed(self.records):
            if (
                record.requirement_key == requirement_key
                and record.requirement_id == requirement_id
                and record.status in PIN_HONOURING
                and not record.blocked
            ):
                found = self.sources.get(requirement_id, {})
                return tuple(found[spec_id] for spec_id in record.spec_ids)
        return ()

    def set_aside_pin(self, requirement_key: str, requirement_id: str) -> SelectedSource | None:
        """The pin's source set aside for `requirement_id`. A `pin` record with no `status` is one
        that set a source aside.
        """
        for record in reversed(self.records):
            if (
                record.tool == "pin"
                and record.requirement_key == requirement_key
                and record.requirement_id == requirement_id
            ):
                if record.status is not None or not record.spec_ids:
                    return None
                return self.sources.get(requirement_id, {}).get(record.spec_ids[0])
        return None

    def scope_kept(
        self, plan: Plan, requirement: DatasetRequirement, sources: Sequence[SelectedSource]
    ) -> ScopeKept:
        """`sources`, found in place of `requirement`'s pin, split into those a referral offers and
        those it withholds because they drop the pin's scope.

        The scope is kept when every reader sums the closed side away, as for G7 in "Germany's share
        of G7 ODA", or ranks over the members of the one group the pin limits it to. A pin set aside
        for leaving open the side a named entity is on keeps its scope on the `_kept_columns`,
        whatever reads it. Every source is offered for any other reader, which needs each member,
        and where the scope would divide a member by itself, as "the United States' share of ODA to
        Kenya" with its total pinned to the United States' figure.
        """
        held = self.set_aside_pin(requirement_revision(requirement), requirement.id)
        if held is None:
            return ScopeKept(offered=tuple(sources))
        if not holds_closed(requirement, held):
            columns = _kept_columns(plan, requirement, held)
            kept = _split_by_scope(held, sources, columns=columns)
            if not kept.withheld:
                return kept
            return kept._replace(repair=kept_scope_repair(kept_scope(plan, requirement, held)))
        if divides_its_member_by_itself(plan, requirement, held):
            return ScopeKept(offered=tuple(sources))
        summed = _sums_its_sides_away(plan, requirement.id)
        if not summed and not _ranks_its_group_members(plan, requirement, held):
            return ScopeKept(offered=tuple(sources))
        kept = _split_by_scope(held, sources)
        repairs = [
            repair
            for word in requirement.across
            if (repair := scope_repair(held, word, members=not summed))
        ]
        repair = "; ".join(repairs) if kept.withheld and repairs else None
        return kept._replace(repair=repair)

    def named_open_pin(self, requirement: DatasetRequirement) -> SelectedSource | None:
        """The pin's source set aside because it leaves open the side a name is on: one that closes
        no side `across` asks for.
        """
        held = self.set_aside_pin(requirement_revision(requirement), requirement.id)
        return None if held is None or holds_closed(requirement, held) else held

    def recorded_source(self, spec_id: str) -> SelectedSource | None:
        """The source a record of this log last named `spec_id` with, in that record's wording."""
        for record in reversed(self.records):
            if (found := self._recorded(record, spec_id)) is not None:
                return found
        return None

    def bound_source(
        self, spec_id: str, *, excluding_revision: str, entities: Sequence[Entity] = ()
    ) -> SelectedSource | None:
        """The source a record names `spec_id` with whose rows bind most of `entities`, the latest
        on a tie, passing over the records serving `excluding_revision`.

        A record whose rows bind none of `entities` still serves when no other binds one. One with
        no rows never does: it states no words.
        """
        best: SelectedSource | None = None
        best_bound = -1
        for record in reversed(self.records):
            if record.revision == excluding_revision:
                continue
            found = self._recorded(record, spec_id)
            if found is None or not found.bound_refs:
                continue
            bound = sum(1 for entity in entities if bound_refs_of(entity, found))
            if bound > best_bound:
                best, best_bound = found, bound
        return best

    def _recorded(self, record: DiscoveryRecord, spec_id: str) -> SelectedSource | None:
        """The source `record` names `spec_id` with, in `record`'s wording, or `None` when it has
        none.

        `sources` has the wording of the latest record, so it is replaced. A record stored before
        records had their wording reads the source as `sources` has it, unless a later record with
        wording wrote the entry since.
        """
        if record.requirement_id is None or spec_id not in record.spec_ids:
            return None
        found = self.sources.get(record.requirement_id, {}).get(spec_id)
        if found is None:
            return None
        if record.rows is None:
            rewritten = any(
                later.sequence > record.sequence
                and later.requirement_id == record.requirement_id
                and later.rows is not None
                and spec_id in later.rows
                for later in self.records
            )
            return None if rewritten else found
        rows = record.rows.get(spec_id)
        if rows is None:
            return None
        return found.model_copy(
            update={
                "bound_refs": rows.bound_refs,
                "resolved_sources": rows.resolved_sources,
                "entity_refs": rows.entity_refs,
                "left_out_nodes": rows.left_out_nodes,
            }
        )

    def _keyed(
        self, requirement_id: str, requirement_key: str | None, spec_id: str
    ) -> SelectedSource:
        """The source `requirement_id` has for `spec_id`, with the wording of the latest record for
        `requirement_key` that has one.
        """
        for record in reversed(self.records):
            if record.requirement_id != requirement_id or record.requirement_key != requirement_key:
                continue
            if (found := self._recorded(record, spec_id)) is not None:
                return found
        return self.sources[requirement_id][spec_id]

    def recorded_definition(self, spec_id: str) -> _RecordedSourceDefinition | None:
        """The verified definition of `spec_id` a source of this log states, its source or one
        offering it as a sibling measure. A version 2 definition is recorded as read. Any other
        identity must hash to `spec_id`.
        """
        for own in reversed(tuple(self.sources.values())):
            for source in reversed(tuple(own.values())):
                identities = (
                    {a.spec_id: a.identity for a in source.elected_measure.alternatives}
                    if source.elected_measure is not None
                    else {}
                )
                if source.identity is not None:
                    identities[source.spec_id] = source.identity
                identity = identities.get(spec_id)
                if identity is None:
                    continue
                if is_version_2(identity) and source.spec_id == spec_id:
                    return _RecordedSourceDefinition(
                        identity, source.groups, source.resolved_sources
                    )
                try:
                    caller_definition(
                        {"schema_version": 1, "spec_id": spec_id, "identity": identity}
                    )
                except (IdentityMismatch, IdentityUnusable):
                    continue
                return _RecordedSourceDefinition(identity, source.groups, source.resolved_sources)
        return None

    def stale_pin_sources(
        self, requirement_key: str, requirement_id: str, pinned_spec_id: str
    ) -> tuple[SelectedSource, ...] | None:
        """The sources found in place of `pinned_spec_id`, or `None` when the pin is not stale: the
        latest answer a pin may be taken from, unblocked, does not name it.
        """
        for record in reversed(self.records):
            if (
                record.tool != "search"
                or record.requirement_key != requirement_key
                or record.requirement_id != requirement_id
                or record.status is None
            ):
                continue
            if (
                record.status not in PIN_HONOURING
                or record.blocked
                or pinned_spec_id in record.spec_ids
            ):
                return None
            found = self.sources.get(requirement_id, {})
            return tuple(found[spec_id] for spec_id in record.spec_ids)
        return None

    def offered_for(self, plan: Plan) -> frozenset[str]:
        """The `spec_id`s a referral of `plan` can offer from this log with no search made for them:
        those found in place of a stale pin, those for a requirement stating a `source`, and the
        candidates of one with no pin.
        """
        offered: set[str] = set()
        for requirement in plan.evidence_requirements:
            if not isinstance(requirement, DatasetRequirement):
                continue
            key = requirement_revision(requirement)
            if requirement.source_spec_id is not None:
                stale = self.stale_pin_sources(key, requirement.id, requirement.source_spec_id)
                offered.update(source.spec_id for source in stale or ())
            if requirement.source is not None:
                offered.update(source.spec_id for source in self.pinnable_for(key, requirement.id))
            if requirement.source_spec_id is None:
                offered.update(
                    source.spec_id for source in self.candidates_for(key, requirement.id)
                )
        return frozenset(offered)

    def nearest_for(self, requirement_key: str, requirement_id: str) -> tuple[SelectedSource, ...]:
        """The nearest real sources the latest matching `no_data` answer named."""
        for record in reversed(self.records):
            if (
                record.requirement_key == requirement_key
                and record.requirement_id == requirement_id
                and record.status is DiscoveryStatus.NO_DATA
            ):
                found = self.sources.get(requirement_id, {})
                return tuple(found[spec_id] for spec_id in record.spec_ids)
        return ()

    def no_data_reason(self, requirement_key: str, requirement_id: str) -> str | None:
        for record in reversed(self.records):
            if (
                record.requirement_key == requirement_key
                and record.requirement_id == requirement_id
                and record.status is DiscoveryStatus.NO_DATA
            ):
                return record.reason
        return None

    def no_data_gap(self, requirement_key: str, requirement_id: str) -> Gap | None:
        """Why the latest matching `no_data` answer has no series, read from its reason on a record
        that states no `gap`.
        """
        for record in reversed(self.records):
            if (
                record.requirement_key == requirement_key
                and record.requirement_id == requirement_id
                and record.status is DiscoveryStatus.NO_DATA
            ):
                return record.gap or part_gap(record.reason)
        return None

    def with_record(
        self, record: DiscoveryRecord, sources: Sequence[SelectedSource] = ()
    ) -> DiscoveryLog:
        """A new log with `record` and `sources`. `record.sequence` is assigned from this log's
        high-water mark, whatever the caller set, so append order survives the union of several
        calls' snapshots.

        Raises:
            ValueError: If `sources` is given for a record naming no requirement.
        """
        next_sequence = max((r.sequence for r in self.records), default=-1) + 1
        rows = (
            {
                source.spec_id: RecordedRows(
                    bound_refs=source.bound_refs,
                    resolved_sources=source.resolved_sources,
                    entity_refs=source.entity_refs,
                    left_out_nodes=source.left_out_nodes,
                )
                for source in sources
            }
            if record.tool in _ROW_TOOLS
            else {}
        )
        record = record.model_copy(update={"sequence": next_sequence, "rows": rows})
        if not sources:
            return DiscoveryLog(records=(*self.records, record), sources=self.sources)
        requirement_id = record.requirement_id
        if requirement_id is None:
            raise ValueError("sources are recorded against the requirement that found them")
        own = self.sources.get(requirement_id, {})
        return DiscoveryLog(
            records=(*self.records, record),
            sources={
                **self.sources,
                requirement_id: {**own, **{source.spec_id: source for source in sources}},
            },
        )


class DatasetKeys(NamedTuple):
    """What `DiscoveryLog.selectable` matches a plan's dataset requirements by, each keyed by
    requirement id.
    """

    requirement_keys: dict[str, str]
    pinned: dict[str, str]
    across: frozenset[str]


def dataset_keys(plan: Plan) -> DatasetKeys:
    datasets = [r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)]
    return DatasetKeys(
        requirement_keys={r.id: requirement_revision(r) for r in datasets},
        pinned={r.id: r.source_spec_id for r in datasets if r.source_spec_id is not None},
        across=frozenset(r.id for r in datasets if r.across),
    )


def load_log(state: SessionState) -> DiscoveryLog:
    """The session's discovery log, empty when none has been written.

    `records` are sorted by `sequence`, since the persisted dict is a union of several calls'
    snapshots and has no order. An earlier release wrote the log as a JSON string with every
    `sequence` 0, so its records are stamped by position.

    A source or record its model rejects invalidates its requirement, which is then discovered
    again: leaving out the one entry would leave a record naming a source the log lacks, or an
    earlier answer standing in for the latest. A rejected record that names no requirement is left
    out alone.
    """
    raw = DISCOVERY_SLOT.read(state)
    if not raw:
        return DiscoveryLog()
    if isinstance(raw, str):
        stored = json.loads(raw)
        stored_records = [
            {**value, "sequence": i} for i, value in enumerate(stored.get("records", ()))
        ]
        stored_sources = stored.get("sources", {})
    else:
        stored_records = list(raw["records"].values())
        stored_sources = raw["sources"]

    errors: list[ValidationError] = []
    invalidated: set[str] = set()
    sources: dict[str, dict[str, SelectedSource]] = {}
    for requirement_id, by_spec in stored_sources.items():
        try:
            sources[requirement_id] = {
                spec_id: SelectedSource.model_validate(value) for spec_id, value in by_spec.items()
            }
        except ValidationError as exc:
            errors.append(exc)
            invalidated.add(requirement_id)
    records: list[DiscoveryRecord] = []
    for value in stored_records:
        try:
            records.append(DiscoveryRecord.model_validate(value))
        except ValidationError as exc:
            errors.append(exc)
            requirement_id = value.get("requirement_id")
            if isinstance(requirement_id, str):
                invalidated.add(requirement_id)
    kept = [record for record in records if record.requirement_id not in invalidated]
    if errors:
        dropped_sources = sum(len(stored_sources[key]) for key in invalidated & set(stored_sources))
        dropped_records = len(stored_records) - len(kept)
        warn_left_out(
            logger,
            DISCOVERY_STATE_KEY,
            errors,
            entries=dropped_records + dropped_sources,
            detail="%d records, %d sources, for %d requirements",
            counts=(dropped_records, dropped_sources, len(invalidated)),
        )
    return DiscoveryLog(
        records=tuple(sorted(kept, key=lambda record: record.sequence)),
        sources={key: found for key, found in sources.items() if key not in invalidated},
    )


def save_log(state: SessionState, log: DiscoveryLog) -> None:
    DISCOVERY_SLOT.write(
        state,
        {
            "records": {record.id: record.model_dump(mode="json") for record in log.records},
            "sources": {
                requirement_id: {
                    spec_id: source.model_dump(mode="json") for spec_id, source in by_spec.items()
                }
                for requirement_id, by_spec in log.sources.items()
            },
        },
    )


def session_token(state: SessionState) -> str:
    """This session's token, minting one when absent. Do not make this a coroutine: only the absence
    of an `await` between the read and the write stops two concurrent calls minting different
    tokens.
    """
    token = DISCOVERY_LOCK_TOKEN_SLOT.read(state)
    if token is None:
        token = uuid.uuid4().hex
        DISCOVERY_LOCK_TOKEN_SLOT.write(state, token)
    return token


def discovery_lock(state: SessionState) -> asyncio.Lock:
    """The lock for this session's budget reservations and log read-modify-writes."""
    token = session_token(state)
    lock = _LOCKS.get(token)
    if lock is None:
        lock = asyncio.Lock()
        _LOCKS[token] = lock
    return lock


def _kept_columns(
    plan: Plan, requirement: DatasetRequirement, held: SelectedSource
) -> frozenset[str]:
    """The role columns whose scope `held`, set aside because it leaves open the side a named entity
    is on, keeps for `requirement`.

    It keeps a flow side it closes where the requirement names no entity: Japan named out of the
    donors the pin binds asks for Japan alone. A side where keeping the scope would divide a
    numerator's parties by themselves is not kept.
    """
    open_columns = {axis.column for axis in held.open_entity_axes or ()}
    named = {flow_side(entity.role) for entity in requirement.entities if entity.role is not None}
    closed = {
        column: side
        for column in {entity.role for entity in held.entities}
        | {group.role for group in held.groups}
        if column not in open_columns
        and (side := flow_side(column)) is not None
        and side not in named
    }
    dividing = _sides_dividing_by_itself(plan, requirement, held, set(closed.values()))
    return frozenset(column for column, side in closed.items() if side not in dividing)


def kept_scope(
    plan: Plan, requirement: DatasetRequirement, held: SelectedSource
) -> list[dict[str, object]]:
    """The parties `held`, a pin set aside, limits its kept columns to, as `search` entities. A
    search sent without them may answer a source that drops them. A group asks for its members
    unless `held` binds its published total.
    """
    columns = _kept_columns(plan, requirement, held)
    kept: list[dict[str, object]] = []
    grouped: set[str] = set()
    for group in held.groups:
        if group.role not in columns or (role := party_role(group.role)) is None:
            continue
        grouped.add(group.role)
        sent: dict[str, object] = {"text": group.label, "role": role}
        if group.ref is not None:
            sent["dcid"] = group.ref
        if not group.reads_total:
            sent["members"] = True
        kept.append(sent)
    kept.extend(
        {"text": entity.label, "dcid": entity.ref, "role": role}
        for entity in held.entities
        if entity.role in columns
        and entity.role not in grouped
        and (role := party_role(entity.role)) is not None
    )
    return kept


def holds_closed(requirement: DatasetRequirement, source: SelectedSource) -> bool:
    return bool(requirement_open_roles(requirement)) and isinstance(
        open_axes_for(requirement.across, source.open_entity_axes), str
    )


def _origin_id(plan: Plan, requirement_id: str) -> str:
    return plan_origins(plan).get(requirement_id, requirement_id)


def _ranks_its_group_members(
    plan: Plan, requirement: DatasetRequirement, held: SelectedSource
) -> bool:
    """Whether every reader of `requirement` ranks over a side `held` limits to the members of one
    group. Judged on the plan as the model wrote it (`authored`).
    """
    ranked = ranked_sides(authored(plan), _origin_id(plan, requirement.id))
    return any(
        flow_side(word) in ranked
        and (role := party_role(word)) is not None
        and group_named(held, word, role, members=True) is not None
        for word in requirement.across
    )


def _sums_its_sides_away(plan: Plan, requirement_id: str) -> bool:
    """Whether every reader of `requirement_id` sums its sides away. Judged on the plan as the model
    wrote it (`authored`), so a copy of a requirement's whole history is judged with the readers
    of the one it copies.
    """
    return summed_by_every_reader(authored(plan), _origin_id(plan, requirement_id))


def divides_its_member_by_itself(
    plan: Plan, requirement: DatasetRequirement, pinned: SelectedSource
) -> bool:
    """Whether `pinned` binds an open side to members a numerator dividing by `requirement` names,
    and to no others.

    Keeping that scope on the denominator would divide the numerator by itself. A pin binding other
    entities there too, as a group whose members include the numerator's, keeps a scope the user may
    have named as the whole, so it is not this case. Parties are compared by graph ref, on the plan
    as the model wrote it (`authored`).
    """
    sides = {side for word in requirement.across if (side := flow_side(word)) is not None}
    return bool(_sides_dividing_by_itself(plan, requirement, pinned, sides))


def _sides_dividing_by_itself(
    plan: Plan, requirement: DatasetRequirement, pinned: SelectedSource, sides: Collection[FlowSide]
) -> frozenset[FlowSide]:
    """The `sides` on which `pinned` binds only parties a numerator dividing by `requirement` names,
    compared by graph ref on the plan as the model wrote it (`authored`).
    """
    written = authored(plan)
    by_id = {item.id: item for item in written.evidence_requirements}
    found: set[FlowSide] = set()
    for divider in _dividers(written, _origin_id(plan, requirement.id)):
        named = side_entities(by_id, divider.numerator)
        members = {one.ref for entity in named for one in own_parties(entity, pinned)}
        for side in sides:
            bound = {one.ref for one in pinned.entities if flow_side(one.role) == side}
            if bound and bound <= members:
                found.add(side)
    return frozenset(found)


def _dividers(
    plan: Plan, requirement_id: str
) -> tuple[ShareOfRequirement | QuotientRequirement, ...]:
    """Each share or quotient that has `requirement_id` as its denominator, directly or through
    aggregates and filters keeping years alone.
    """
    found: list[ShareOfRequirement | QuotientRequirement] = []
    for reader, read_id in party_readers(plan, requirement_id):
        if isinstance(reader, ShareOfRequirement | QuotientRequirement):
            if reader.denominator.input_id == read_id:
                found.append(reader)
        elif isinstance(reader, AggregateRequirement):
            found.extend(_dividers(plan, reader.id))
    return tuple(found)


def party_readers(plan: Plan, requirement_id: str) -> list[tuple[EvidenceRequirement, str]]:
    """Each requirement that takes the parties of `requirement_id`, with the id it reads them by,
    looking past a filter keeping years alone. Such a filter nothing reads takes them itself, as
    its rows are shown.
    """
    found: list[tuple[EvidenceRequirement, str]] = []
    for reader in plan.evidence_requirements:
        if requirement_id not in inputs_of(reader):
            continue
        through = (
            party_readers(plan, reader.id)
            if isinstance(reader, FilterRequirement) and keeps_years_alone(reader)
            else []
        )
        found += through or [(reader, requirement_id)]
    return found


def summed_by_every_reader(plan: Plan, requirement_id: str) -> bool:
    """Whether every requirement reading `requirement_id` is an aggregate grouped by no entity,
    which computes the same figure whether a side is open or names a group's members. Any other
    reader treats the two apart. True when nothing reads it.
    """
    return all(
        isinstance(reader, AggregateRequirement) and GroupBy.ENTITY not in reader.group_by
        for reader, _ in party_readers(plan, requirement_id)
    )


def ranked_sides(plan: Plan, requirement_id: str) -> frozenset[FlowSide]:
    """The sides of a flow every requirement reading `requirement_id` ranks over, empty unless each
    is such a rank. A rank orders a side's members one by one, so naming the group a pin limits
    the side to ranks the members the pin had.
    """
    sides: set[FlowSide] = set()
    for reader, _ in party_readers(plan, requirement_id):
        if not isinstance(reader, RankRequirement):
            return frozenset()
        axis = reader.axis if reader.axis is not None else _sole_role(plan, reader.input_id)
        if axis is None or (side := flow_side(axis)) is None:
            return frozenset()
        sides.add(side)
    return frozenset(sides)


def _sole_role(plan: Plan, requirement_id: str) -> str | None:
    """The role of the one role dimension the requirement's frame has, `None` when it has several or
    none.
    """
    shape = frame_shapes(plan).get(requirement_id)
    if shape is None or len(shape.roles) != 1:
        return None
    return shape.roles[0].role


def group_named(source: SelectedSource, word: str, role: str, *, members: bool) -> Entity | None:
    """The entity naming the one group `source` limits the `across` word's side to. Named for its
    `members`, a group the source binds as a published total gives `None`, since only its members
    would meet it.
    """
    label = closing_group(source, word)
    if label is None:
        return None
    side = flow_side(word)
    ref = next(
        (g.ref for g in source.groups if g.label == label and flow_side(g.role) == side), None
    )
    if not members:
        return Entity(name=label, role=role, dcid=ref)
    if any(
        group.reads_total
        for group in source.groups
        if group.label == label and flow_side(group.role) == side
    ):
        return None
    return Entity(name=label, role=role, members=True, dcid=ref)
