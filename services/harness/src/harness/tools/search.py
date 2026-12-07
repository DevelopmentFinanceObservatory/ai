"""The orchestrator's `search` tool, the resolver it calls and the search context it passes."""

from __future__ import annotations

import logging
from types import FunctionType
from typing import TYPE_CHECKING, Any, Protocol

from common.mcp.warning_audience import for_model
from data_mcp.search.tool import MAX_RAW_QUERY_CHARS, SearchContext, SearchPart

from harness.pipeline.contracts import ResolverError
from harness.pipeline.surface.context import current_user_message
from harness.plan.search.scope_choices import PartScope, carried_entries
from harness.plan.state.plan_slots import SessionState
from harness.tools.arguments import (
    add_next_steps,
    invalid_arguments,
    offer_text_retries,
    record_text_searched,
    text_offered,
)
from harness.tools.budgets import service_failed, spend
from harness.tools.call import OrchestratorCall
from harness.tools.fetch import asked_roles, open_roles, share_sides
from harness.tools.texts import NOTHING_TO_SEARCH, TEXT_TOO_LONG, TEXT_WITH_PARTS
from harness.turn.slots.searches import conversation_readings, store_search

if TYPE_CHECKING:
    from harness.tools.build import ToolContext

logger = logging.getLogger(__name__)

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
    """Stands in for data-mcp `search`: the question and its search parts ->
    the search digest (`harness.pipeline.contracts.resolver_digest`).

    A parsed search sends its parts, with `question` the user's words sent
    beside them, which Search echoes and does not read, or `None`. A raw-text
    search (`raw_text=True`) sends the words Search reads as `question` and no
    parts. `context` is the conversation a parsed search is made in
    (`_search_context`); a raw-text search is sent none.
    """

    async def __call__(
        self,
        *,
        question: str | None,
        parts: list[dict[str, Any]],
        raw_text: bool = False,
        context: SearchContext | None = None,
    ) -> dict[str, Any]: ...


def _search_context(state: SessionState) -> SearchContext:
    """The conversation a parsed search is made in: the user's message for the
    turn (`current_user_message`) and the entries carried from the scope
    choices of every earlier search, the earlier turns' readings
    (`ORCHESTRATOR_PRIOR_LEDGER_KEY`) and then this turn's
    (`ORCHESTRATOR_SEARCHES_KEY`), oldest first (`carried_entries`), less
    the axes the planner's own words settled on a reading (`planner_axes`).
    """
    scoped = [reading for reading in conversation_readings(state) if reading.get("scope")]
    scopes = [PartScope.model_validate(reading["scope"]) for reading in scoped]
    planner = {
        scope.compiled.spec_id: reading["planner_axes"]
        for scope, reading in zip(scopes, scoped, strict=True)
        if reading.get("planner_axes")
    }
    return SearchContext(
        user_message=current_user_message.get() or None,
        carried_entries=[
            entry.model_dump(mode="json", exclude_none=True)
            for entry in carried_entries(scopes, planner=planner)
        ],
    )


def build_search(ctx: ToolContext) -> FunctionType:
    """The orchestrator's `search` tool over `ctx`."""
    resolver = ctx.resolver

    async def search(
        call: OrchestratorCall,
        parts: list[SearchPart] | None = None,
        text: str | None = None,
    ) -> dict[str, Any]:
        """Search DFO's data for every measured thing a question asks for.

        `parts` is one entry per measured variable in the question, each with
        the entities, time, unit or sources the question gives for that
        variable, as spoken. A follow-up that leans on earlier turns ("the
        same for Ghana", "show those over time") fills its parts from them:
        what the follow-up changes comes from it, and the rest (measure,
        places, period, roles and operations) from the turn it leans on. If Search reports an ambiguous source, ask the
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
        (`role_not_resolved`). A "by
        creditor" or "which donors" question leaves that flow side open in
        `open_roles`. A total across a side leaves it out of `open_roles` and
        names the population the user asked for: "aid to Ethiopia from all
        donors" names "all donors" as a `from` entity, which covers official
        and private donors, and a donor side left unnamed on DAC2a covers
        official donors only. For a named population, search binds the
        source's published total. Where the source publishes none, search
        departs `whole_total_unpublished` and returns the members, whose sum
        is the total. Where the source holds no series of that total, such as
        "official donors" on the CRS, search finds no data. A published total
        stands in only where no operation runs over its side: any operation
        over `origin` or `destination`, `aggregate` included, opens that side and keeps its members. Search
        lists "official donors" member by member only where the dataset holds
        no private donors, and otherwise refuses `entity_role_not_admitted`:
        open the donor side and keep the parties whose
        `financingProvider_party_kind` is `party` and
        `financingProvider_party_class` is `official`. Keep `open_roles` when the
        user explicitly asks to break down that side: "Who are Kenya's top 5 creditors?" is
        `{"variable": "external debt", "entities": [{"text": "Kenya", "role": "debtor"}], "open_roles": ["creditor"], "operations": [{"verb": "rank", "phrase": "top 5 creditors", "over": "origin"}]}`.
        With `share_of`, `variable` names the share's numerator measure alone, without the share
        wording (e.g. 'bilateral ODA'). A rank over place,
        category or year has no flow side. A worldwide country
        ranking is a rank `over` "place" with no entity. A donor or creditor
        ranking uses `origin`; a recipient or debtor ranking uses
        `destination`. A flow role may contain countries and organisations, so
        opening it does not restrict the entity type. A scoped country ranking
        keeps its scope: "top 5 African countries" keeps `{"text": "Africa", "members": true}`,
        and an explicitly named country stays an entity,
        independently of the ranking axis. Do not add "World" as a stand-in for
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

        `text` has Search read words itself, as written. Send it alone for a
        question with no measure to parse, such as "what can you tell me about
        Kenya?". Send it with one part in `parts` to search that part once
        more, when the part's result carries `retry_with_text`: Search reads
        `text` and nothing in the part, so the part stays as it was sent.
        Beside a part whose result carried no `retry_with_text`, Search reads
        the part alone. Send
        one part's question at a time this way: Search gives every part of the
        text the places and years it reads, and the sources it names or
        excludes, so `text` keeps the user's words for the part's sources.

        Returns the result's `kind`: a `resolution` reads each part
        separately; a `catalogue` means the question asked what data DFO
        holds, answered with no parts, a `reading` saying so, and, for each
        dataset or publisher the question named, `sources` with its ref,
        label, kind and a dataset's `documentation` or a publisher's
        `datasets`. A source with none of those carries `unread` when it was
        not read, or its read failed in a way a retry may change; `refused`,
        the code of a read a retry would not change, such as `node_not_held`,
        `not_readable`, `request_invalid` or `capability_unavailable`; or
        `unlisted` for a publisher the catalogue groups no datasets under.
        For an `unread`, `refused` or `unlisted` source, whether DFO holds it
        is unknown.
        A `declined` answer's `sources` are all `unread`. A `declined` means
        Search would not answer, with a reason, such as a question outside
        DFO's scope or one that needs analysis. Then
        `parts`, one per part: its `status` (definite: a spec_id to fetch;
        candidates: readings to choose between, each with a spec_id and
        label; no_data or unsupported: with warnings and, for no_data, its
        `category` (unresolved or absent) and a `reason` code saying why; a
        part refused because an entity's words could mean several places or
        parties lists each such entity under `ambiguous_entities`, with its
        `text`, `role` and the `label` and `dcid` of each candidate; a part
        refused because search could not
        apply a phrase of it adds those phrases as `unbound_qualifiers` and,
        as `flagged_match`, the sentence of the match it found without
        them, which answers a broader question), a part worth one more search with the user's words says so in `retry_with_text`, what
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
        if text is not None and not text.strip():
            text = None
        if text is None and not parts:
            logger.warning("orchestrator search: neither parts nor text")
            return invalid_arguments(
                call, "search", [({"loc": "parts", "type": "missing"}, NOTHING_TO_SEARCH)]
            )
        if text is not None and parts and len(parts) > 1:
            logger.warning("orchestrator search: text with %d parts", len(parts))
            return invalid_arguments(
                call, "search", [({"loc": "parts", "type": "too_long"}, TEXT_WITH_PARTS)]
            )
        if text is not None and len(text) > MAX_RAW_QUERY_CHARS:
            logger.warning("orchestrator search: text of %d characters", len(text))
            return invalid_arguments(
                call,
                "search",
                [({"loc": "text", "type": "string_too_long"}, TEXT_TOO_LONG)],
            )
        spent = spend(call, "search")
        if spent:
            return spent
        parts = parts or []
        # The user's words go through Search's raw-text door alone, or as the retry
        # this turn offered the part's measure; beside any other part, the part is
        # searched as sent, with the words beside it.
        raw_text = text is not None and (not parts or text_offered(call.state, parts[0]))
        try:
            if raw_text:
                digest = await resolver(question=text, parts=[], raw_text=True)
            else:
                digest = await resolver(
                    question=text,
                    parts=[part.model_dump(exclude_none=True) for part in parts],
                    context=_search_context(call.state),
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
            share_sides=[share_sides(part) for part in parts] if tied else [],
        )
        if raw_text:
            record_text_searched(call.state, parts)
        else:
            offer_text_retries(call.state, parts, readings, tied=tied)
        add_next_steps(readings)
        found: dict[str, Any] = {
            "kind": digest.get("kind") or "resolution",
            "parts": [_model_reading(reading) for reading in readings],
        }
        if not readings:
            if digest.get("status") is not None:
                found["status"] = digest["status"]
            found["warnings"] = [w.get("message") for w in for_model(digest.get("warnings") or [])]
            # A catalogue answer's reading and the documentation of each source it named.
            found.update({key: digest[key] for key in ("reading", "sources") if key in digest})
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
