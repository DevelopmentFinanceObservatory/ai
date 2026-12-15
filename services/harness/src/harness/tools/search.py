"""The orchestrator's `search` tool, the resolver it calls and the search context it passes."""

from __future__ import annotations

from collections.abc import Collection
from types import FunctionType
from typing import TYPE_CHECKING, Annotated, Any, Protocol

from common.mcp.warning_audience import for_model
from data_mcp.search.tool import MAX_PARTS, SearchContext, SearchPart
from pydantic import Field

from harness.pipeline.contracts import ResolverError
from harness.pipeline.surface.context import current_user_message
from harness.plan.search.alternatives import (
    HeldScope,
    PartAlternatives,
    carried_entries,
    scope_held,
)
from harness.plan.search.dataset_definition import PartRecords
from harness.plan.search.scope_choices import PartScope
from harness.plan.state.slot import SessionState
from harness.tools.arguments import add_next_steps
from harness.tools.budgets import service_failed, spend
from harness.tools.call import OrchestratorCall
from harness.tools.fetch import asked_roles, open_roles
from harness.turn.slots.searches import conversation_readings, store_search
from harness.turn.slots.units import held_part_records, record_imported_definitions

if TYPE_CHECKING:
    from harness.tools.build import ToolContext

# Skills a search result names, as shown to the model; the rest are counted.
_SKILLS_SHOWN = 5

# Beside the skills a result names: load them in the same response as `fetch`,
# which costs no extra model call.
SKILLS_NOTE = (
    "Load the relevant ones with get_skill alongside fetch, so you have more context "
    "before formulating your reply."
)


def _model_reading(reading: dict[str, Any]) -> dict[str, Any]:
    """`reading` as the model reads it: a copy holding only the warnings a model reads
    (`common.mcp.warning_audience.for_model`). The stored reading keeps every
    warning, which harness code reads. A part Search refused, `unsupported` or
    `no_data` it could not read (`category` `unresolved`), keeps only the warnings
    that explain a refusal, as data-mcp's search digest shows it; a `no_data` part
    read as `unsupported` here keeps its `category` `absent` and is no refusal."""
    if not reading.get("warnings"):
        return reading
    status, category = reading.get("status"), reading.get("category")
    refused = (status == "unsupported" and category != "absent") or (
        status == "no_data" and category == "unresolved"
    )
    return {**reading, "warnings": for_model(reading["warnings"], refused=refused)}


class Resolver(Protocol):
    """Stands in for data-mcp `search`: the search parts -> the search digest
    (`harness.pipeline.contracts.resolver_digest`).

    `context` is the conversation the search is made in (`_search_context`). `held` is
    what the conversation already holds of the datasets' records
    (`harness.turn.slots.units.held_part_records`), which the digest does not read again.
    """

    async def __call__(
        self,
        *,
        parts: list[dict[str, Any]],
        context: SearchContext | None = None,
        held: PartRecords | None = None,
    ) -> dict[str, Any]: ...


def _search_context(state: SessionState) -> SearchContext:
    """The conversation a parsed search is made in: the user's message for the
    turn (`current_user_message`) and the entries carried from how every earlier
    search counted its part, the earlier turns' readings
    (`ORCHESTRATOR_PRIOR_LEDGER_KEY`) and then this turn's
    (`ORCHESTRATOR_SEARCHES_KEY`), oldest first (`carried_entries`), less
    the axes the planner's own words settled on a reading (`planner_axes`).

    A reading of a resolve block holds its scope record (`SearchReading.scope`), and
    one of a `/v2` part its scope alternatives (`SearchReading.scope_options`).
    """
    held: list[tuple[str, HeldScope, Collection[str]]] = []
    for reading in conversation_readings(state):
        planner = tuple(reading.get("planner_axes") or ())
        pin = str(reading.get("spec_id") or "")
        if reading.get("scope"):
            held.append((pin, scope_held(PartScope.model_validate(reading["scope"])), planner))
        elif reading.get("scope_options"):
            options = PartAlternatives.model_validate(reading["scope_options"])
            held.append((pin, HeldScope(alternatives=options, settled={}), planner))
    return SearchContext(
        user_message=current_user_message.get() or None,
        carried_entries=[
            entry.model_dump(mode="json", exclude_none=True) for entry in carried_entries(held)
        ],
    )


def build_search(ctx: ToolContext) -> FunctionType:
    """The orchestrator's `search` tool over `ctx`."""
    resolver = ctx.resolver

    async def search(
        call: OrchestratorCall,
        parts: Annotated[list[SearchPart], Field(min_length=1, max_length=MAX_PARTS)],
    ) -> dict[str, Any]:
        """Search DFO's data for every measured thing a question asks for.

        `parts` is one entry per measured variable in the question, each with
        the entities, time, unit or sources the question gives for that
        variable, as spoken. A follow-up that leans on earlier turns ("the
        same for Ghana", "show those over time") fills its parts from them:
        what the follow-up changes comes from it, and the rest (measure,
        places, period and roles) from the turn it leans on. If Search reports an ambiguous source, ask the
        user which candidate they mean, then set that source entry's `ref`
        to the chosen candidate's reference, keeping its text and exclusion.
        A publisher's indicator code that the user or a skill gives
        ("DT.TDS.DEGG.CD") goes in the part's `source_code`, and `variable`
        holds the user's words for the measure, or the code itself when the
        user gives none. When search reports the code ambiguous
        (`source_code_ambiguous`), retry with a `sources` entry naming one of
        the sources it lists. An entity that names a set of places keeps
        the set's name as its text, with `members: true` when the question
        asks for each member on its own: "African countries" is
        `{"text": "Africa", "members": true}`, and "Africa" alone is the
        region as one place. All parts go in one call. A flow measure such
        as aid, donors or recipients needs `role` on each entity in
        `entities`, as spoken. Use `to` for a recipient and `from` for a
        donor. Aid to Kenya is `{"text": "Kenya", "role": "to"}`. Names an
        earlier turn gave as donors or recipients keep that side when the
        user points back at them ("those donors"): each goes with `from` or
        `to`, since search refuses names it cannot place on a side
        (`role_not_resolved`). A breakdown by a category is asked in
        `variable` with "by <category>" wording ("ODA by sector"). A future or
        target year goes in `time` as `YYYY`, so search answers that the year
        is unavailable when it is. A "by
        creditor" or "which donors" question leaves that flow side open in
        `open_roles`. A total across a side leaves it out of `open_roles` and
        names the population the user asked for: "aid to Ethiopia from all
        donors" names "all donors" as a `from` entity. On official-finance
        measures (DAC2a, CRS flows 10 and 60), "all donors" and a donor side
        left unnamed read the official donors only, which search states as
        `official_donors_read`, and "official donors" is the whole donor side.
        A private donor named on ODA gets no data. On other measures "all
        donors" covers official and private donors, and where they list
        private donors search refuses "official donors"
        (`entity_role_not_admitted`): open the donor side and keep the parties
        whose `financingProvider_party_kind` is `party` and
        `financingProvider_party_class` is `official`. For a named population,
        search binds the source's published total. Where the source publishes
        none, search departs `whole_total_unpublished` and returns the
        members, whose sum is the total. A party whose members several
        reporting organisations file comes back as those members, to be
        summed from the fetched frame. "Who are Kenya's top 5
        creditors?" is `{"variable": "external debt", "entities": [{"text":
        "Kenya", "role": "debtor"}], "open_roles": ["creditor"]}`. A flow role
        may contain countries and organisations, so opening it does not
        restrict the entity type. A ranking among a set's members keeps the
        set: "top 5 African countries" keeps `{"text": "Africa", "members":
        true}`, and a country the user names stays an entity. Do not add
        "World" as a stand-in for
        an open population; retain it when the user asks for the World total.
        Two entities written alike stay two rows when each carries its `name`
        or `dcid`, never both: "aid from Congo to Congo" sends
        `{"text": "Congo", "role": "from", "name": "Democratic Republic of the Congo"}`
        and `{"text": "Congo", "role": "to", "name": "Republic of the Congo"}`,
        and an `entity_ambiguous` row is resent with the chosen candidate's
        `dcid`, keeping its `text` and `role`.

        A comparison of two categories of one measure ("health versus
        education aid") is one part per category, each with `separate: true`,
        and so is any other comparison sent as several parts;
        search may otherwise merge parts that differ in one category or
        place into one answer. A total over several categories ("health
        and education aid") stays one part.

        Returns `parts`, one per part: its `status` (definite: a spec_id to fetch;
        candidates: readings to choose between, each with a spec_id and
        label; no_data or unsupported: with warnings and, for no_data, its
        `category` (unresolved or absent) and a `reason` code saying why; a
        part refused because an entity's words could mean several places or
        parties lists each such entity under `ambiguous_entities`, with its
        `text`, `role` and the `label` and `dcid` of each candidate; a part
        refused because search could not
        apply a phrase of it adds those phrases as `unbound_qualifiers` and,
        as `flagged_match`, the sentence of the match it found without
        them, which answers a broader question), what
        it resolved to in words, its
        warnings, its `departures` from what was asked when search states
        any, its `held` lines on partly reported or projected years the
        window reaches, its `group_readings` when it reads a named group as the
        group's published total, and the window it covers. A definite part
        whose count search chose among others states it as `counted_as`,
        with other counts under `alternatives` and the same count in other
        prices under `other_prices`, each with its spec_id and label. A
        definite part whose prices the user left open over several years
        lists `open_prices`, the prices the unit question can ask about, the
        prices search read first. A definite part lists the `source_codes` of the
        indicators it found, each with the publisher that issues it when
        search names one. And
        `skills`: background a result calls for, each by id and
        description, loaded with get_skill, and `more_skills`, how many
        more the result names.
        """
        spent = spend(call, "search")
        if spent:
            return spent
        try:
            digest = await resolver(
                parts=[part.model_dump(exclude_none=True) for part in parts],
                context=_search_context(call.state),
                held=held_part_records(call.state),
            )
        except ResolverError as exc:
            # The service's own code and retry mode word the user's line for
            # the failed search.
            return service_failed(exc.refusal, exc.refusal.get("message") or str(exc))
        # Search answers parts in the order asked, so a digest names the part
        # at its own position when the counts agree. When they do not, no
        # digest is tied to a part, and none records parties asked.
        digests = digest.get("part_digests") or []
        tied = len(parts) == len(digests)
        readings = store_search(
            call.state,
            digest,
            asked=[asked_roles(part) for part in parts] if tied else [],
            held_open=[open_roles(part) for part in parts] if tied else [],
        )
        await record_imported_definitions(
            call.state, [str(part["spec_id"]) for part in digests if part.get("spec_id")]
        )
        add_next_steps(readings)
        found: dict[str, Any] = {"parts": [_model_reading(reading) for reading in readings]}
        # `graph_envelope`'s `skills`: every skill the result names, as
        # `{"id", "description"}`, most specific first.
        skills = digest.get("skills") or []
        if skills:
            found["skills"] = skills[:_SKILLS_SHOWN]
            found["skills_note"] = SKILLS_NOTE
            if len(skills) > _SKILLS_SHOWN:
                found["more_skills"] = len(skills) - _SKILLS_SHOWN
        return found

    return search
