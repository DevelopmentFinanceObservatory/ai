"""The house policy a reference and a plan are held to: Search's own elections.

A `/v2` part lists every option of each rule axis it offers, with the one it is
counted on active and what settled it (`settled_by`: Search's default rule, the
part's own words, or a switch), read with
`harness.plan.search.alternatives.part_alternatives`. A plan follows the policy when
every choice it reads holds Search's default, or an option the user's words state. An
option Search offers that the words never state is a departure. This module restates
no rule of Search's; it reads Search's choices and Search's reading of the task's
words, and nothing else.

The user's words are the task's question and brief (and an amendment's text). They
license an option in three ways:

- Search's stated-scope reader (`POST /api/search/stated-scope`,
  `common.apis.client.LiveApisClient.read_stated_scopes`) reads the option from them,
  on the axes it reads (provider and measure basis);
- a search part's own words settled the option (`settled_by` `asked`) and its label
  occurs in them, as for sector and region words;
- the task names the option in `picks` (`Pick`), for a choice the words make
  that the reader leaves unstated, such as a brief naming two options.

`departures` checks a plan's sources against that licence. `resolve_pin` turns a
reference's pin, a part of the task's own searches, into the dataset id the policy
gives it: the part's own dataset where the words state nothing it does not hold, else
the dataset dfo-apis stores for the part edited onto the stated options (route 5 with
the part's dataset id as base and the option ids as `scope_options`, posted through
`harness.pipeline.translation.discovery.resolution.resolve_definition_at`), as the
planner compiles a pin on its calculation's options
(`harness.agents.planner.reads.source_reads.compile_on_basis`).

A source this release cannot read fails closed: `departures` names a block keeping no
`/v2` part, and a part listing a scope axis outside the rule axes, the unit and the
source, so a choice on an axis it cannot read is never passed unseen.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from common.apis.client import LiveApisClient
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from data_mcp.upstream.nodes import NodeOutcome
from data_mcp.upstream.resolution import ResolutionOutcome
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSchema
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.discover_source import SEARCH
from harness.pipeline.translation.discovery.resolution import resolve_definition_at
from harness.plan.search.alternatives import (
    RULE_AXES,
    SWITCHED,
    AxisAlternatives,
    HeldScope,
    PartAlternatives,
    answered_part,
    mark_searched_axes,
    mark_settled_axes,
    part_alternatives,
    part_held,
    settled_after_edit,
)
from harness.plan.search.answer import dataset_id, spec_block_view
from harness.plan.search.dataset_definition import read_dataset_definition
from harness.plan.search.scope_choices import mark_planner_axes, planner_axes
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import WINDOWED_PINS_SLOT, AlignedPin
from harness.plan.state.standing import held_sources
from pydantic import BaseModel, ConfigDict

# The provider option the policy leaves open on a restricted total (a part binding a
# sector): Search's default there counts imputed multilateral aid, which dfo-skills'
# `crs-named-donor-total` rule leaves out. References follow Search and are tagged.
INCLUSIVE = "provider:inclusive"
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
    """The user's words as the policy reads them: each text normalised (`words`) and
    every `(axis, option_id)` Search's reader read a text to state (`stated`)."""

    words: tuple[str, ...]
    stated: frozenset[tuple[str, str]] = frozenset()

    def says(self, phrase: str) -> bool:
        """Whether `phrase` occurs in any text, case and spacing aside."""
        wanted = _normal(phrase)
        return bool(wanted) and any(wanted in text for text in self.words)

    def stated_on(self, axis: str) -> str | None:
        """The one option the texts state on `axis`; `None` where they state none, or
        two different ones."""
        options = {option for stated_axis, option in self.stated if stated_axis == axis}
        return next(iter(options)) if len(options) == 1 else None


def words_of(task: Any) -> list[str]:
    """The user's words an `entry.Task` holds: its question, its brief and, for an
    amendment, the change the user typed on the card."""
    amendment = getattr(task, "amendment", None)
    return [task.question, task.brief, *([amendment.text] if amendment is not None else [])]


async def read_texts(texts: Sequence[str], *, base_url: str) -> Texts:
    """`texts` as Search's stated-scope reader at `base_url` reads them.

    Raises:
        common.apis.errors.LiveApisError: The reader refused the call or answered
            outside its contract.
    """
    async with LiveApisClient(base_url=base_url) as client:
        readings = await client.read_stated_scopes(texts=list(texts))
    return Texts(
        words=tuple(_normal(text) for text in texts),
        stated=frozenset(
            (entry.axis, entry.option_id) for reading in readings for entry in reading.entries
        ),
    )


@dataclass(frozen=True)
class Departure:
    """A choice a plan's source holds that the user's words do not license, or a
    scope record the check cannot read. `code` is `unstated`, `unreadable` (the
    record does not validate) or `unread_choice` (it holds a choice this release
    leaves out); `axis`, `active` and `provenance` name the choice where there is one."""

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
    """Whether the user's words license `axis`'s active option (the module docstring)."""
    active = axis.active
    if active is None:
        return True
    if (axis.axis, active.id) in texts.stated:
        return True
    if any(pick.axis == axis.axis and pick.option_id == active.id for pick in picks):
        return True
    return active.settled_by == "asked" and texts.says(active.label)


# The axes a `/v2` part lists that are not rule axes and that the policy has no choice
# to read on: the unit, which a plan states itself, and the source the part reads.
_UNRULED_AXES = frozenset({"unit", "source"})


def _unread_axes(part: Mapping[str, Any]) -> list[str]:
    """Each scope axis `part` lists that is neither a rule axis
    (`harness.plan.search.alternatives.RULE_AXES`) nor one the policy leaves alone."""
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
    """Each choice of `sources`, spec blocks by spec id, that departs from Search's
    default with no licence in `texts` or `picks`.

    A block is read as the `/v2` part it keeps (`harness.plan.search.alternatives.held_scope`).
    An axis is checked when something other than Search's default rule settled it
    (`HeldScope.settled_by` is not `assumed`), or it is one the planner settled
    (`harness.plan.search.scope_choices.planner_axes`). A calculation's input moved
    onto the option another source holds follows that source (`_realigned`). A part
    with no rule axes, as for GDP or population, holds nothing to check. A block of
    `None`, a source with no block on record, and a block keeping no `/v2` part are
    named `unreadable`; a part listing a scope axis this release does not read is named
    `unread_choice`.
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


# What settles an axis as Search's default: its default rule, or the dataset a
# described part holds, which states no other choice.
_DEFAULTS = frozenset({"assumed", "held"})


def _realigned(
    spec_id: str,
    axis: AxisAlternatives,
    scopes: Mapping[str, HeldScope],
    departed: Collection[tuple[str, str]],
) -> bool:
    """Whether `axis` is a calculation's realignment of its input onto another
    source's option, which the policy follows as it follows that source.

    The plan's admission compiles an input of a calculation on the option another
    input holds, so both count alike (`harness.agents.planner.reads.source_reads.compile_on_basis`),
    and records the axis it moved as switched
    (`harness.plan.search.alternatives.SWITCHED`). Such a choice is licensed when
    another source of the plan holds the same option on the same axis and that
    source's choice departs from nothing.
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
    """The spec block of each of `spec_ids`, the sources a plan reads: the block on
    record in `state` (`harness.plan.state.standing.held_sources`), else, for a copy of a pin over
    a requirement's window (`harness.plan.state.plan_slots.WINDOWED_PINS_SLOT`), its pin's, else the
    block a search in the planner's words answered (`searched`, `SearchWatch.blocks`),
    else the block on record whose identity is the source's (its workflow
    `SelectedSource.identity`) apart from the requested window; `None` for one
    with none of these.

    A resubmit of a definition is not read: Search states every choice its
    identity holds as its default there, so a departure would read as none. A
    source translation resubmitted on other years therefore reads the choices of
    the block it was resubmitted from, which the window does not change.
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
    """`identity` less its requested window, as one comparable key; `None` for no
    identity."""
    if not isinstance(identity, Mapping):
        return None
    return json.dumps(
        {k: v for k, v in identity.items() if k != "requested_window"}, sort_keys=True
    )


class SearchWatch:
    """A tool surface that passes every call to `surface` and keeps the spec block of
    each definite part a `search` answered (`blocks`), as the answer's digest states it
    (`harness.pipeline.answer_digest.answer_digest`), by spec id, the first answer's,
    marked as a search in the planner's words marks it
    (`harness.plan.search.alternatives.mark_searched_axes`), as translation's discovery holds
    a block it found (`harness.pipeline.translation.discovery.discover_source.found_blocks`)."""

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
    """The spec ids a plan's workflow retrieves, in binding order, each once."""
    workflow = (plan or {}).get("workflow") or {}
    return list(
        dict.fromkeys(
            spec_id
            for binding in workflow.get("evidence_bindings") or ()
            if isinstance(spec_id := binding.get("spec_id"), str)
        )
    )


# --- Reference pins ------------------------------------------------------------------


@dataclass(frozen=True)
class PinRead:
    """What the policy pins one part to: `spec_id`, `how` (`default`, the part's own
    dataset; `stated`, Search's compile of the options the words state; `failed`,
    none, with `failure` saying why, Search's code where it gave one), a row per
    axis (`axes`), `tags` naming an open policy question the pin meets, the spec
    block it reads (`block`), and, for a stated compile, the pin as production holds
    a compiled one (`harness.plan.state.plan_slots.AlignedPin` as JSON, `aligned`)."""

    spec_id: str | None
    how: str
    axes: list[dict[str, Any]] = field(default_factory=list)
    failure: str | None = None
    tags: tuple[str, ...] = ()
    block: Mapping[str, Any] | None = None
    aligned: dict[str, Any] | None = None


def block_spec_id(block: Mapping[str, Any]) -> str | None:
    """The dataset id a spec block names (`harness.plan.search.answer.spec_block_view`)."""
    spec_id = block.get("spec_id")
    return spec_id if isinstance(spec_id, str) else None


def axis_rows(
    alternatives: PartAlternatives,
    *,
    settled: Mapping[str, str],
    held: HeldScope | None,
    switched: Collection[str],
) -> list[dict[str, Any]]:
    """A row per rule axis of a `/v2` part counted as `alternatives`: its axis, the
    option the held part's axis held (`old_active`, `None` where it had none), the one
    it holds, what settled it (`settled`, else the option's own `settled_by`), and
    whether the words switched it."""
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
    """The open policy questions a part counted as `alternatives`, each axis settled as
    `settled` says, meets."""
    provider = alternatives.axis("provider")
    active = provider.active if provider is not None else None
    if (
        active is not None
        and active.id == INCLUSIVE
        and settled.get("provider") == "assumed"
        and alternatives.axis("sector") is not None
    ):
        return (INCLUSIVE_ON_RESTRICTED,)
    return ()


def claimed_options(recording: Mapping[str, Any]) -> frozenset[tuple[str, str]]:
    """Each `(axis, option_id)` a part of `recording`'s searches holds because its own
    words asked for it (`settled_by` `asked`)."""
    return frozenset(
        (axis.axis, axis.active.id)
        for search in recording.get("searches") or ()
        for part in (search.get("answer") or {}).get("parts") or ()
        if isinstance(part, Mapping)
        for axis in part_alternatives(part).axes
        if axis.active is not None and axis.active.settled_by == "asked"
    )


async def resolve_pin(  # noqa: PLR0911 -- one distinct failure per way a pin fails
    surface: Any,
    part: Mapping[str, Any],
    texts: Texts,
    *,
    held: Mapping[str, Any] | None = None,
    claimed: Collection[tuple[str, str]] = (),
) -> PinRead:
    """The dataset id the policy pins `part`, a fresh search's `/v2` part, to.

    Where the texts state an option on an axis whose active option Search settled
    otherwise than by the part's own words, the part is edited onto the stated options
    on route 5 (the module docstring) through `surface`; an option the part does not
    offer, or offers as unavailable, or that dfo-apis refuses or stores a dataset off,
    fails the pin with the code it gave. An axis the part's own words settled (`asked`)
    is left, and so is an option another part's words already state (`claimed`,
    `claimed_options`): Search's reader reads a text whole, so "total US ODA ... US
    bilateral aid" states bilateral, which the bilateral part's words hold and the
    total's do not. `held` is the `/v2` part the task's held recording answered, for
    the per-axis rows.
    """
    spec_id = dataset_id(part)
    block = spec_block_view(part)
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
    if not switches:
        settled = settled_after_edit(alternatives, moved=())
        return PinRead(
            spec_id,
            "default",
            axis_rows(alternatives, settled=settled, held=held_scope, switched=()),
            tags=_tags(alternatives, settled),
            block=block,
        )
    if spec_id is None:
        return PinRead(None, "failed", failure="the part names no dataset")
    option_ids = tuple(sorted(switches.values()))
    try:
        edited, _ = await resolve_definition_at(surface, spec_id=spec_id, scope_options=option_ids)
    except DefinitionNotResolvedError as exc:
        return PinRead(None, "failed", failure=f"compile refused: {exc.code or exc}")
    compiled_id = dataset_id(edited) if edited.get("status") == "definite" else None
    if compiled_id is None:
        return PinRead(None, "failed", failure="compile answered no one dataset")
    now = part_alternatives(edited)
    held_now = {axis.axis: axis.active.id for axis in now.axes if axis.active is not None}
    if missed := [axis for axis, option in switches.items() if held_now.get(axis) != option]:
        return PinRead(None, "failed", failure=f"compile holds another option on {missed}")
    settled = settled_after_edit(alternatives, moved=switches)
    definition = await read_dataset_definition(compiled_id)
    digest = answer_digest(
        {"parts": [dict(edited)]},
        skill_descriptions={},
        definitions={compiled_id: definition} if definition is not None else None,
    )
    mark_settled_axes(digest, settled)
    mark_planner_axes(digest, planner_axes(block) | set(switches))
    aligned = AlignedPin(
        origin=spec_id,
        option_ids=option_ids,
        spec_id=compiled_id,
        digest=digest,
        definition=definition,
    )
    return PinRead(
        compiled_id,
        "stated",
        axis_rows(now, settled=settled, held=held_scope, switched=switches),
        tags=_tags(now, settled),
        block=digest.get("spec_block"),
        aligned=aligned.model_dump(mode="json"),
    )
