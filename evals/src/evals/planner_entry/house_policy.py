"""The house policy a reference and a plan are held to: Search's own elections.

Search elects one option on each scope axis of a part (`resolved.scope_choices`,
read with `harness.plan.search.scope_choices.PartScope.from_search`): its default under a
declared rule, or the option the words it read state. A plan follows the policy
when every choice it reads holds Search's default, or an option the user's words
state. An option Search offers that the words never state is a departure. This
module restates no rule of Search's; it reads Search's choices and Search's reading
of the task's words, and nothing else.

The user's words are the task's question and brief (and an amendment's text). They
license an option in three ways:

- Search's stated-scope reader (`POST /api/search/stated-scope`,
  `common.apis.client.LiveApisClient.read_stated_scopes`) reads the option from them,
  on the axes it reads (provider and measure basis);
- an explicit entry's words (`data_mcp.search.scope.TextOrigin`), which Search's binder
  read from a search part, occur in them, as for sector and region words;
- the task names the option in `picks` (`Pick`), for a choice the words make
  that the reader leaves unstated, such as a brief naming two options.

`departures` checks a plan's sources against that licence. `resolve_pin` turns a
reference's pin, a part of the task's own searches, into the spec id the policy
gives it: the part's compiled spec where the words state nothing it does not
hold, else the dataset dfo-apis stores for the part edited onto the stated options
(route 5 with the part's spec id as base and the option ids as `scope_options`,
posted through `harness.pipeline.translation.discovery.resolution.resolve_definition_at`), as
the planner compiles a pin on its calculation's options
(`harness.agents.planner.reads.source_reads.compile_on_basis`).

A scope record this release cannot read fails closed: `departures` parses each
block itself and names a block whose record does not validate, or whose choices
`PartScope.from_search` leaves out (`harness.plan.search.scope_choices._readable_choices`), so a
choice on an axis it cannot read is never passed unseen.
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
    PartAlternatives,
    mark_searched_axes,
    mark_settled_axes,
    part_alternatives,
    scope_alternatives,
    settled_after_edit,
)
from harness.plan.search.answer import dataset_id
from harness.plan.search.dataset_definition import read_dataset_definition
from harness.plan.search.scope_choices import (
    PartScope,
    ScopeChoice,
    mark_planner_axes,
    planner_axes,
)
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import WINDOWED_PINS_SLOT, AlignedPin
from harness.plan.state.standing import held_sources
from pydantic import BaseModel, ConfigDict, ValidationError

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


def _licensed(choice: ScopeChoice, scope: PartScope, texts: Texts, picks: Collection[Pick]) -> bool:
    """Whether the user's words license `choice`'s active option (the module docstring)."""
    if (choice.axis, choice.active) in texts.stated:
        return True
    if any(pick.axis == choice.axis and pick.option_id == choice.active for pick in picks):
        return True
    return any(
        entry.axis == choice.axis
        and entry.option_id == choice.active
        and entry.origin.kind == "text"
        and texts.says(entry.origin.text)
        for entry in scope.entries
    )


def departures(
    sources: Mapping[str, Mapping[str, Any] | None],
    texts: Texts,
    picks: Collection[Pick] = (),
) -> list[Departure]:
    """Each choice of `sources`, spec blocks by spec id, that departs from Search's
    default with no licence in `texts` or `picks`.

    A choice is checked when its provenance is not `default`, or its axis is one the
    planner settled (`harness.plan.search.scope_choices.planner_axes`). A calculation's input
    compiled onto the option another source holds follows that source
    (`_realigned`). A block with no scope
    choices, as for GDP or population, holds nothing to check. A block of `None`, a
    source with no block on record, is named `unreadable`.
    """
    found: list[Departure] = []
    scopes: dict[str, PartScope] = {}
    checked: list[tuple[str, ScopeChoice, PartScope]] = []
    for spec_id, block in sources.items():
        if block is None:
            found.append(Departure(spec_id, "unreadable"))
            continue
        raw = (block.get("resolved") or {}).get("scope_choices")
        if raw is None:
            continue
        try:
            scope = PartScope.from_search(raw)
        except ValidationError:
            found.append(Departure(spec_id, "unreadable"))
            continue
        scopes[spec_id] = scope
        raw_choices = raw.get("choices") if isinstance(raw, Mapping) else None
        if isinstance(raw_choices, list) and len(raw_choices) > len(scope.choices):
            found.append(Departure(spec_id, "unread_choice"))
        planners = planner_axes(block)
        checked += [
            (spec_id, choice, scope)
            for choice in scope.choices
            if choice.provenance != "default" or choice.axis in planners
        ]
    departed = [
        (spec_id, choice)
        for spec_id, choice, scope in checked
        if not _licensed(choice, scope, texts, picks)
    ]
    held = {(spec_id, choice.axis) for spec_id, choice in departed}
    for spec_id, choice in departed:
        if _realigned(spec_id, choice, scopes, held):
            continue
        found.append(
            Departure(
                spec_id,
                "unstated",
                axis=choice.axis,
                active=choice.active,
                provenance=choice.provenance,
            )
        )
    return found


def _realigned(
    spec_id: str,
    choice: ScopeChoice,
    scopes: Mapping[str, PartScope],
    departed: Collection[tuple[str, str]],
) -> bool:
    """Whether `choice` is a calculation's realignment of its input onto another
    source's option, which the policy follows as it follows that source.

    The plan's admission compiles an input of a calculation on the option another
    input holds, so both count alike (`harness.agents.planner.reads.source_reads.compile_on_basis`),
    as an explicit entry from the choice (`data_mcp.search.scope.ChoiceOrigin`). Such a
    choice is licensed when another source of the plan holds the same option on
    the same axis and that source's choice departs from nothing.
    """
    scope = scopes[spec_id]
    entry = next((e for e in scope.entries if e.axis == choice.axis), None)
    if entry is None or entry.origin.kind != "choice" or entry.option_id != choice.active:
        return False
    return any(
        other_id != spec_id
        and (other_id, choice.axis) not in departed
        and any(c.axis == choice.axis and c.active == choice.active for c in other.choices)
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
    compile; `stated`, Search's compile of the options the words state; `failed`,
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
    """The spec id a spec block names, as a search envelope or a digest states it."""
    spec_id = block.get("spec_id") or (block.get("definition") or {}).get("spec_id")
    return spec_id if isinstance(spec_id, str) else None


def _scope(block: Mapping[str, Any] | None) -> PartScope | None:
    raw = ((block or {}).get("resolved") or {}).get("scope_choices")
    if raw is None:
        return None
    try:
        return PartScope.from_search(raw)
    except ValidationError:
        return None


def axis_rows(
    scope: PartScope, *, held: PartScope | None, switched: Collection[str]
) -> list[dict[str, Any]]:
    """A row per choice of `scope`: its axis, rule, the option the held part's choice
    on that axis held (`old_active`, `None` where it had none), the one it holds,
    its provenance, whether the words switched it, and both rule versions. A
    default that moved under one rule version moved with the data; under another,
    with the policy."""
    old = {choice.axis: choice.active for choice in held.choices} if held else {}
    return [
        {
            "axis": choice.axis,
            "rule": choice.rule,
            "old_active": old.get(choice.axis),
            "new_active": choice.active,
            "provenance": choice.provenance,
            "stated": choice.axis in switched,
            "old_rule_version": held.rule_version if held else None,
            "rule_version": scope.rule_version,
        }
        for choice in scope.choices
    ]


def edited_rows(
    alternatives: PartAlternatives,
    *,
    settled: Mapping[str, str],
    held: PartScope | None,
    switched: Collection[str],
) -> list[dict[str, Any]]:
    """`axis_rows` for a `/v2` part an edit stored, read from its `alternatives`: what
    settled each axis is `settled` (`harness.plan.search.alternatives.settled_after_edit`),
    and the part states no rule or rule version, so both read `None`."""
    old = {choice.axis: choice.active for choice in held.choices} if held else {}
    return [
        {
            "axis": axis.axis,
            "rule": None,
            "old_active": old.get(axis.axis),
            "new_active": axis.active.id if axis.active is not None else None,
            "provenance": settled.get(axis.axis),
            "stated": axis.axis in switched,
            "old_rule_version": held.rule_version if held else None,
            "rule_version": None,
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


def _scope_tags(scope: PartScope) -> tuple[str, ...]:
    """`_tags` of a resolve block's scope record."""
    alternatives = scope_alternatives(scope)
    return _tags(alternatives, settled_after_edit(alternatives, moved=()))


def claimed_options(recording: Mapping[str, Any]) -> frozenset[tuple[str, str]]:
    """Each `(axis, option_id)` an explicit entry read from a part's own words
    settles in `recording`'s searches."""
    claimed: set[tuple[str, str]] = set()
    for search in recording.get("searches") or ():
        for part in (search.get("envelope") or {}).get("parts") or ():
            scope = _scope(part.get("spec") if isinstance(part, Mapping) else None)
            claimed.update(
                (entry.axis, entry.option_id)
                for entry in (scope.entries if scope is not None else ())
                if entry.provenance == "explicit" and entry.origin.kind == "text"
            )
    return frozenset(claimed)


async def resolve_pin(  # noqa: PLR0911 -- one distinct failure per way a pin fails
    surface: Any,
    block: Mapping[str, Any],
    texts: Texts,
    *,
    held: Mapping[str, Any] | None = None,
    claimed: Collection[tuple[str, str]] = (),
) -> PinRead:
    """The spec id the policy pins `block`, a fresh search part's spec block, to.

    Where the texts state an option on an axis whose choice Search settled by
    default to another, the part is edited onto the stated options on route 5 (the
    module docstring) through `surface`; an option the part does not offer, or
    offers as unavailable, or that dfo-apis refuses or stores a dataset off, fails
    the pin with the code it gave. A choice the part's own words settled (`explicit`) is left, and so
    is an option another part's words already state (`claimed`, `claimed_options`):
    Search's reader reads a text whole, so "total US ODA ... US bilateral aid" states
    bilateral, which the bilateral part's words hold and the total's do not. `held`
    is the part the task's held recording answered, for the per-axis rows.
    """
    spec_id = block_spec_id(block)
    scope = _scope(block)
    held_scope = _scope(held)
    if scope is None:
        if ((block.get("resolved") or {}).get("scope_choices")) is not None:
            return PinRead(None, "failed", failure="unreadable scope choices")
        return PinRead(spec_id, "default", block=block)
    switches: dict[str, tuple[ScopeChoice, str]] = {}
    for choice in scope.choices:
        stated = texts.stated_on(choice.axis)
        if (
            stated is None
            or stated == choice.active
            or choice.provenance == "explicit"
            or (choice.axis, stated) in claimed
        ):
            continue
        option = next((o for o in choice.options if o.option_id == stated), None)
        if option is None:
            return PinRead(None, "failed", failure=f"{stated} not offered on {choice.axis}")
        if option.availability.status == "unavailable":
            code = option.availability.code or "unavailable"
            return PinRead(None, "failed", failure=f"{stated}: {code}")
        switches[choice.axis] = (choice, stated)
    if not switches:
        return PinRead(
            spec_id,
            "default",
            axis_rows(scope, held=held_scope, switched=()),
            tags=_scope_tags(scope),
            block=block,
        )
    if spec_id is None:
        return PinRead(None, "failed", failure="the part names no spec id")
    option_ids = tuple(sorted(option for _, option in switches.values()))
    try:
        part, _ = await resolve_definition_at(surface, spec_id=spec_id, scope_options=option_ids)
    except DefinitionNotResolvedError as exc:
        return PinRead(None, "failed", failure=f"compile refused: {exc.code or exc}")
    compiled_id = dataset_id(part) if part.get("status") == "definite" else None
    if compiled_id is None:
        return PinRead(None, "failed", failure="compile answered no one dataset")
    alternatives = part_alternatives(part)
    held_now = {axis.axis: axis.active.id for axis in alternatives.axes if axis.active is not None}
    if missed := [axis for axis, (_, option) in switches.items() if held_now.get(axis) != option]:
        return PinRead(None, "failed", failure=f"compile holds another option on {missed}")
    settled = settled_after_edit(scope_alternatives(scope), moved=switches)
    definition = await read_dataset_definition(compiled_id)
    digest = answer_digest(
        {"parts": [dict(part)]},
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
        edited_rows(alternatives, settled=settled, held=held_scope, switched=switches),
        tags=_tags(alternatives, settled),
        block=digest.get("spec_block"),
        aligned=aligned.model_dump(mode="json"),
    )
