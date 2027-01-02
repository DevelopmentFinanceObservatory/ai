"""The house policy a reference and a plan are held to: Search's elections.

A plan follows the policy when every choice it reads is Search's default or an option the user's
words state. This module restates no rule of Search's. The words license an option when Search's
stated-scope reader reads it from them, when a search part settled it as `asked` and its label
occurs in them, or when the task names it in `picks`, for a choice the reader leaves unstated.

A source this release cannot read fails closed, so a choice on an axis it cannot read is never
passed unseen.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from common.apis.auth import apis_auth_provider
from common.apis.client import LiveApisClient
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from data_mcp.upstream.nodes import NodeOutcome
from data_mcp.upstream.resolution import ResolutionOutcome
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSchema
from harness.pipeline.translation.discovery.deadline import SEARCH
from harness.plan.search.alternatives import (
    RULE_AXES,
    SWITCHED,
    AxisAlternatives,
    HeldScope,
    PartAlternatives,
    answered_part,
    mark_searched_axes,
    part_alternatives,
    part_held,
    settled_after_edit,
)
from harness.plan.search.answer import dataset_id, entry_block
from harness.plan.search.scope_choices import planner_axes
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import WINDOWED_PINS_SLOT
from harness.plan.state.standing import held_sources
from pydantic import BaseModel, ConfigDict

# Left open on a restricted total: Search's default there counts imputed multilateral aid, which
# dfo-skills' `crs-named-donor-total` rule leaves out. References follow Search and are tagged.
INCLUSIVE = "flow_scope:inclusive"
INCLUSIVE_ON_RESTRICTED = "inclusive_on_restricted_total"


class Pick(BaseModel):
    """An option a task's words choose that Search's reader leaves unstated, such as
    a brief naming two options: the axis, the option and the words that choose it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    axis: str
    option_id: str
    words: str


def _normal(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


@dataclass(frozen=True)
class Texts:
    """The user's words, normalised, and every `(axis, option_id)` Search's reader reads in them."""

    words: tuple[str, ...]
    stated: frozenset[tuple[str, str]] = frozenset()

    def says(self, phrase: str) -> bool:
        wanted = _normal(phrase)
        return bool(wanted) and any(wanted in text for text in self.words)

    def stated_on(self, axis: str) -> str | None:
        """`None` where the texts state no option on `axis`, or two different ones."""
        options = {option for stated_axis, option in self.stated if stated_axis == axis}
        return next(iter(options)) if len(options) == 1 else None


def words_of(task: Any) -> list[str]:
    """For an amendment, the change the user typed on the card counts too."""
    amendment = getattr(task, "amendment", None)
    return [task.question, task.brief, *([amendment.text] if amendment is not None else [])]


async def read_texts(texts: Sequence[str], *, base_url: str) -> Texts:
    """Raises `LiveApisError` when the reader refused the call or answered outside its contract."""
    async with LiveApisClient(
        base_url=base_url,
        datasets_principal=os.environ.get("DATASETS_FIRST_PARTY_PRINCIPAL"),
        auth=apis_auth_provider(base_url=base_url),
    ) as client:
        readings = await client.read_stated_scopes(texts=list(texts))
    return Texts(
        words=tuple(_normal(text) for text in texts),
        stated=frozenset(
            (entry.axis, entry.option_id) for reading in readings for entry in reading.entries
        ),
    )


@dataclass(frozen=True)
class Departure:
    """A choice the user's words do not license (`unstated`), or a record the check cannot read:
    `unreadable` does not validate, `unread_choice` has a choice this release leaves out.
    """

    spec_id: str
    code: str
    axis: str | None = None
    active: str | None = None
    provenance: str | None = None

    def line(self) -> str:
        if self.axis is None:
            return f"{self.spec_id}: {self.code}"
        return f"{self.spec_id}: {self.axis} {self.active} ({self.provenance}) {self.code}"

    def record(self) -> dict[str, str | None]:
        return {
            "spec_id": self.spec_id,
            "code": self.code,
            "axis": self.axis,
            "active": self.active,
            "provenance": self.provenance,
        }


def _licensed(axis: AxisAlternatives, texts: Texts, picks: Collection[Pick]) -> bool:
    active = axis.active
    if active is None:
        return True
    if (axis.axis, active.id) in texts.stated:
        return True
    if any(pick.axis == axis.axis and pick.option_id == active.id for pick in picks):
        return True
    return active.settled_by == "asked" and texts.says(active.label)


# Not rule axes, and the policy has no choice on them: a plan states its unit itself.
_UNRULED_AXES = frozenset({"unit", "source"})


def _unread_axes(part: Mapping[str, Any]) -> list[str]:
    return list(
        dict.fromkeys(
            axis
            for alternative in part.get("alternatives") or ()
            if isinstance(alternative, Mapping)
            and alternative.get("relation") == "scope"
            and isinstance(axis := alternative.get("axis"), str)
            and axis not in RULE_AXES
            and axis not in _UNRULED_AXES
        )
    )


def departures(
    sources: Mapping[str, Mapping[str, Any] | None],
    texts: Texts,
    picks: Collection[Pick] = (),
) -> list[Departure]:
    """Each choice of `sources` that departs from Search's default with no licence.

    An axis is checked when something other than Search's default rule settled it, or the planner
    did. A calculation's input moved onto the option another source has follows that source. A part
    with no rule axes, as for GDP or population, has nothing to check.
    """
    found: list[Departure] = []
    scopes: dict[str, HeldScope] = {}
    checked: list[tuple[str, AxisAlternatives]] = []
    for spec_id, block in sources.items():
        part = answered_part(block)
        if part is None:
            found.append(Departure(spec_id, "unreadable"))
            continue
        if _unread_axes(part):
            found.append(Departure(spec_id, "unread_choice"))
        scope = part_held(part, block)
        scopes[spec_id] = scope
        planners = planner_axes(block)
        checked += [
            (spec_id, axis)
            for axis in scope.alternatives.axes
            if axis.active is not None
            and (scope.settled_by(axis.axis) not in _DEFAULTS or axis.axis in planners)
        ]
    departed = [(spec_id, axis) for spec_id, axis in checked if not _licensed(axis, texts, picks)]
    held = {(spec_id, axis.axis) for spec_id, axis in departed}
    for spec_id, axis in departed:
        if _realigned(spec_id, axis, scopes, held):
            continue
        active = axis.active
        assert active is not None
        found.append(
            Departure(
                spec_id,
                "unstated",
                axis=axis.axis,
                active=active.id,
                provenance=scopes[spec_id].settled_by(axis.axis),
            )
        )
    return found


# `held` is the dataset a described part has, which states no other choice.
_DEFAULTS = frozenset({"assumed", "held"})


def _realigned(
    spec_id: str,
    axis: AxisAlternatives,
    scopes: Mapping[str, HeldScope],
    departed: Collection[tuple[str, str]],
) -> bool:
    """Whether `axis` was moved onto another source's option to make a calculation's inputs alike.

    The plan's admission does that and records the axis as switched. It is licensed when a source
    with the same option on the same axis departs from nothing.
    """
    active = axis.active
    if active is None or scopes[spec_id].settled.get(axis.axis) != SWITCHED:
        return False
    return any(
        other_id != spec_id
        and (other_id, axis.axis) not in departed
        and (held := other.alternatives.axis(axis.axis)) is not None
        and held.active is not None
        and held.active.id == active.id
        for other_id, other in scopes.items()
    )


def plan_sources(
    state: Mapping[str, Any],
    spec_ids: Iterable[str],
    searched: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The spec block of each source a plan reads, or `None` for one with no block on record.

    A source translation resubmitted on other years reads the choices of the block it was
    resubmitted from. The resubmit's answer is not read, because Search states every choice of the
    identity as its default there, so a departure would read as none.
    """
    held = held_sources(dict(state))
    copies = WINDOWED_PINS_SLOT.read(dict(state))
    searched = searched or {}
    plan = load_plan(dict(state))
    identities = (
        {source.spec_id: source.identity for source in plan.workflow.sources}
        if plan is not None and plan.workflow is not None
        else {}
    )
    by_identity: dict[str, Mapping[str, Any]] = {}
    for known in [*(s.block for s in held.values() if s.block is not None), *searched.values()]:
        key = _windowless((known.get("definition") or {}).get("identity"))
        if key is not None:
            by_identity.setdefault(key, known)

    def block(spec_id: str) -> Mapping[str, Any] | None:
        if (source := held.get(spec_id)) is not None and source.block is not None:
            return source.block
        if (copy := copies.get(spec_id)) is not None:
            return block(copy.windowed_from)
        if (found := searched.get(spec_id)) is not None:
            return found
        key = _windowless(identities.get(spec_id))
        return by_identity.get(key) if key is not None else None

    return {spec_id: block(spec_id) for spec_id in spec_ids}


def _windowless(identity: object) -> str | None:
    if not isinstance(identity, Mapping):
        return None
    return json.dumps(
        {k: v for k, v in identity.items() if k != "requested_window"}, sort_keys=True
    )


class SearchWatch:
    """A tool surface that passes every call on and keeps the spec block of each definite part a
    `search` answered, the first answer's for each spec id.
    """

    def __init__(self, surface: Any) -> None:
        self._surface = surface
        self.blocks: dict[str, dict[str, Any]] = {}
        self.misses: list[str] = surface.misses

    def __getattr__(self, name: str) -> Any:
        return getattr(self._surface, name)

    async def list_tools(self) -> list[ToolSchema]:
        return await self._surface.list_tools()

    async def resolve_entities(
        self, scope: Mapping[str, Sequence[str]]
    ) -> dict[str, dict[str, ResolutionOutcome]]:
        return await self._surface.resolve_entities(scope)

    async def describe_nodes(self, dcids: Sequence[str]) -> Mapping[str, NodeOutcome]:
        return await self._surface.describe_nodes(dcids)

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        answer = await self._surface.call_tool(op=op, arguments=arguments, on_progress=on_progress)
        searched = None if answer.is_error else (answer.meta or {}).get(SEARCH_ANSWER_META_KEY)
        if op == SEARCH and isinstance(searched, Mapping) and searched.get("status") != "declined":
            for summary in answer_digest(searched, skill_descriptions={})["part_digests"]:
                spec = summary.get("spec_block")
                if summary.get("status") != "definite" or not isinstance(spec, Mapping):
                    continue
                spec_id = block_spec_id(spec)
                if spec_id is None or spec_id in self.blocks:
                    continue
                digest: dict[str, Any] = {"spec_block": dict(spec)}
                mark_searched_axes(digest, spec_id=spec_id)
                self.blocks[spec_id] = digest["spec_block"]
        return answer


def workflow_spec_ids(plan: Mapping[str, Any] | None) -> list[str]:
    workflow = (plan or {}).get("workflow") or {}
    return list(
        dict.fromkeys(
            spec_id
            for binding in workflow.get("evidence_bindings") or ()
            if isinstance(spec_id := binding.get("spec_id"), str)
        )
    )


@dataclass(frozen=True)
class PinRead:
    """What the policy pins one part to. `how` is `default`, `stated` (the plan's admission compiles
    an option the words state from the part) or `failed`, with `failure` saying why.
    """

    spec_id: str | None
    how: str
    axes: list[dict[str, Any]] = field(default_factory=list)
    failure: str | None = None
    tags: tuple[str, ...] = ()
    block: Mapping[str, Any] | None = None


def block_spec_id(block: Mapping[str, Any]) -> str | None:
    spec_id = block.get("spec_id")
    return spec_id if isinstance(spec_id, str) else None


def axis_rows(
    alternatives: PartAlternatives,
    *,
    settled: Mapping[str, str],
    held: HeldScope | None,
    switched: Collection[str],
) -> list[dict[str, Any]]:
    """A row per rule axis. `old_active` is the option the held part had, `None` where it had none."""
    old = (
        {axis.axis: axis.active.id for axis in held.alternatives.axes if axis.active is not None}
        if held is not None
        else {}
    )
    return [
        {
            "axis": axis.axis,
            "old_active": old.get(axis.axis),
            "new_active": axis.active.id if axis.active is not None else None,
            "provenance": settled.get(axis.axis)
            or (axis.active.settled_by if axis.active is not None else None),
            "stated": axis.axis in switched,
        }
        for axis in alternatives.axes
    ]


def _tags(alternatives: PartAlternatives, settled: Mapping[str, str]) -> tuple[str, ...]:
    provider = alternatives.axis("flow_scope")
    active = provider.active if provider is not None else None
    if (
        active is not None
        and active.id == INCLUSIVE
        and settled.get("flow_scope") == "assumed"
        and alternatives.axis("sector") is not None
    ):
        return (INCLUSIVE_ON_RESTRICTED,)
    return ()


def claimed_options(recording: Mapping[str, Any]) -> frozenset[tuple[str, str]]:
    """Each `(axis, option_id)` a part has because its words asked for it (`asked`)."""
    return frozenset(
        (axis.axis, axis.active.id)
        for search in recording.get("searches") or ()
        for part in (search.get("answer") or {}).get("parts") or ()
        if isinstance(part, Mapping)
        for axis in part_alternatives(part).axes
        if axis.active is not None and axis.active.settled_by == "asked"
    )


def resolve_pin(
    part: Mapping[str, Any],
    texts: Texts,
    *,
    held: Mapping[str, Any] | None = None,
    claimed: Collection[tuple[str, str]] = (),
) -> PinRead:
    """The dataset id the policy pins `part` to: always the shown part's, the one route 4 shows.

    Where the texts state another option on an axis, the plan's admission compiles it from the shown
    part, so an option the part does not offer, or offers as unavailable, fails the pin. An axis the
    part's words settled is left, and so is an option another part's words state (`claimed`):
    Search's reader reads a text whole, so "total US ODA ... US bilateral aid" states bilateral,
    which belongs to the bilateral part and not to the total.
    """
    spec_id = dataset_id(part)
    alternatives = part_alternatives(part)
    held_scope = part_held(held, None) if held is not None else None
    switches: dict[str, str] = {}
    for axis in alternatives.axes:
        stated = texts.stated_on(axis.axis)
        active = axis.active
        if (
            stated is None
            or (active is not None and (active.id == stated or active.settled_by == "asked"))
            or (axis.axis, stated) in claimed
        ):
            continue
        option = axis.option(stated)
        if option is None:
            return PinRead(None, "failed", failure=f"{stated} not offered on {axis.axis}")
        if option.status == "unavailable":
            return PinRead(None, "failed", failure=f"{stated}: {option.reason or 'unavailable'}")
        switches[axis.axis] = stated
    if spec_id is None:
        return PinRead(None, "failed", failure="the part names no dataset")
    settled = settled_after_edit(alternatives, moved=switches)
    rows = axis_rows(alternatives, settled=settled, held=held_scope, switched=switches)
    for row in rows:
        row["new_active"] = switches.get(row["axis"], row["new_active"])
    return PinRead(
        spec_id,
        "stated" if switches else "default",
        rows,
        tags=_tags(alternatives, settled),
        block=entry_block(part),
    )
