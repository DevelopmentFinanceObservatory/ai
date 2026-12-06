"""The orchestrator's tools, over the resolver, executor and tool surface the workflow uses.

`search` asks data-mcp's `search` once for every part of a question;
`fetch` retrieves one dataset and describes its frames; `make_charts`
draws on the canvas through the graph's own presentation checks;
`get_skill` loads a skill a search result named, and a file it links
with `path`; `recall` returns an earlier turn's plan record,
readings or a canvas component in full; `explain_dfo` reads dfo-faq, DFO's
own description of itself, beside the live counts of what DFO holds
(`harness.dfo_faq`); `sources` reads data-mcp's catalogue of the datasets DFO
holds, or one dataset's documentation. `ask_user` and `plan` record one pending
action and hand off (`orchestrator.call.HANDED_OFF`): the orchestrator's run ends on the
call, and the turn pauses for the user's answer or runs the plan path.

The model sees digests only: part readings, frame views, one-line
summaries, and of a drawn card what it holds and the figures a reply may
state (`harness.reply_figures`). It sees no rows. Frames are named to it by short
ids (`harness.graph.state.frame_id_for`) kept in the turn's state, so `make_charts`
can only draw a frame `fetch` or an executed plan produced this turn, after
`describe_frame` answered for it. `search` also stores every part it
read, failed ones included, as a `harness.turn_records.SearchReading`
holding more than the model sees, and `fetch` adds its outcome to the
readings of its spec_id. A `fetch` of a spec_id with no stored block but a
definition on record, such as another count a search result offers, first
reads its own block from Search's answer for that definition
(`_recorded_block`), the way a plan's pin is read. A `fetch` that would retrieve what an earlier
`fetch` this turn retrieved returns that fetch's frames without a call
(`_fetch_key`). A `fetch` of a spec_id that a fetch or a plan step was
refused as `capability_unavailable` this turn is refused without a call. A
`get_data` call that does not complete, through a transport failure or an MCP
error, is a refusal the model may retry, as an unreachable skill read is.
Each tool's calls per turn are capped (`harness.graph.state.BUDGETS`), except
`make_charts`' calls that draw nothing, which are capped per frame arrival: a
fetch or plan hand-back that adds a frame clears their count. The download
surface fetches one dataset and never plans.

Every tool validates the model's arguments against its annotations before its
body runs (`_validated_arguments`), so a malformed argument comes back to the
model as an error naming the field, and the body receives model instances.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import weakref
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from typing import Annotated, Any, Literal

import httpx2
from analysis_mcp.runner.derived import read_graph_nodes
from common.reading.breakdown_labels import CellLabels, entity_role_columns, label_cells
from data_mcp.get_data.models import Breakdown
from data_mcp.refusals.codes import ToolErrorCode
from data_mcp.search.tool import MAX_RAW_QUERY_CHARS, SearchPart
from mcp import MCPError
from mcp.types import REQUEST_TIMEOUT
from pydantic import Field

from harness.chart_binding import MAX_CHARTS_PER_CALL, TopMembers
from harness.chart_intent import (
    PLACEMENT_FAULT,
    ChartIntent,
    ChartRefusal,
    change_refused,
    same_select,
)
from harness.frame_rows import frame_reads_once, frame_work
from harness.graph.interfaces import Executor
from harness.graph.state import (
    ORCHESTRATOR_FRAMES_KEY,
    ORCHESTRATOR_GIVEN_BACK_ASKS_KEY,
    ORCHESTRATOR_READINGS_KEY,
    ORCHESTRATOR_SPECS_KEY,
    ORCHESTRATOR_UNAVAILABLE_KEY,
    DescribedFrame,
    PendingAsk,
    PendingPlan,
    count_call,
    forget_plan_steps,
    frame_plan_ref,
    open_parts,
    prices_forms,
    prices_question,
    register_frames,
    store_search,
    stored_mapping,
    unit_asks,
)
from harness.pipeline.contracts import HarnessCode, ResolverError
from harness.pipeline.prices import measure_key
from harness.pipeline.stated_scope import StatedScopeReader
from harness.pipeline.surface.skills import GET_SKILL
from harness.pipeline.surface.tool_surface import ToolSurface, ToolSurfaceUnavailableError
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.pins import PartNotResolvedError
from harness.plan.search.envelope import source_from_spec_block
from harness.plan.search.families import default_reading, is_family
from harness.plan.state.standing import with_blocks
from harness.price_gate import serve_part
from harness.public_mcp.ops.refusals import pointer_root
from harness.reply_figures import card_result, drawn_series, labelled, series_cells, unplaced_names
from harness.studio_state import CardRemoval, RecallPart, RecallRefusedError
from harness.tools.arguments import (
    _SEARCH_ARGUMENT_HINTS,
    _add_next_steps,
    _invalid_arguments,
    _offer_text_retries,
    _record_text_searched,
    _text_offered,
    _validated_arguments,
)
from harness.tools.asks import (
    AskedOutput,
    _ask_breakdowns,
    _asks_across_years,
    _asks_refusal,
    _breakdowns_missing,
    _named_spec_ids,
    _pend,
    _questions_refusal,
)
from harness.tools.budgets import (
    _charts_spent,
    _failed,
    _figures_unread,
    _held_entry,
    _licensed_window,
    _period_note_entry,
    _service_failed,
    _spend,
    _stated_frames,
)
from harness.tools.call import OrchestratorCall
from harness.tools.charts import (
    _CANVAS_SERIES_KEY,
    _CUT_SUFFIX,
    _DRAWN_CARDS_KEY,
    Chart,
    _card_identity,
    _card_title,
    _chart_request,
    _coordinate_rows,
    _cut_note,
    _decided,
    _drawn_store_ref,
    _not_drawn,
    _title_refusal,
    _unchanged_intent,
    _whole_clause,
    _whole_note,
    _window_note,
    current_chart_entry,
)
from harness.tools.fetch import (
    _FETCHES_KEY,
    FetchScope,
    _asked_roles,
    _attach_fetch,
    _empty_outcome,
    _fetch_key,
    _Fetched,
    _named_as,
    _open_roles,
    _recorded_block,
    _share_sides,
    _spec_block,
    _unresolved_refusal,
    _within,
)
from harness.tools.recall import _nothing_removed_note
from harness.tools.reference import (
    CANNOT_DESCRIBE_DFO,
    DfoFaqUnavailable,
    read_counts,
    read_dfo_faq,
)
from harness.tools.search import _SKILLS_SHOWN, Resolver, _search_context
from harness.tools.shared import AskQuestion
from harness.tools.texts import _NOTHING_TO_SEARCH, _TEXT_TOO_LONG, _TEXT_WITH_PARTS
from harness.wire import RetryMode

logger = logging.getLogger(__name__)

TOOL_NAMES = (
    "search",
    "fetch",
    "make_charts",
    "ask_user",
    "plan",
    "get_skill",
    "explain_dfo",
    "sources",
    "recall",
    "remove_cards",
)

# data-mcp's catalogue of what DFO holds and each dataset's documentation.
SOURCES = "sources"


def build_orchestrator_tools(
    *,
    resolver: Resolver,
    executor: Executor,
    surface: ToolSurface | None = None,
    dfo_faq_surface: ToolSurface | None = None,
    definition_surface: ToolSurface | None = None,
    recall_part: Callable[..., Awaitable[dict[str, Any]]] | None = None,
    canvas_series: Callable[[], list[str]] | None = None,
    canvas_cards: Callable[[], list[dict[str, Any]]] | None = None,
    remove_cards: Callable[..., Awaitable[CardRemoval]] | None = None,
    stated_scope: StatedScopeReader | None = None,
) -> list[Any]:
    """The orchestrator's tools, bound to this server's resolver, executor and tool surface.

    `dfo_faq_surface` is the surface `explain_dfo` reads dfo-faq and the
    counts of what DFO holds through, and `sources` the catalogue and a
    dataset's documentation: the bare one, off the Activity feed, since each
    tool's own call is the step the user sees. Left unset, `explain_dfo` says
    it cannot describe DFO and `sources` that it is not available.
    `definition_surface` is the surface `fetch` resolves a definition on
    record through (`_recorded_block`), the bare one, off the Activity feed,
    as the graph's `seed` node stores definitions. Left unset, such a fetch
    is refused.
    `recall_part` is the callable `harness.studio_state.make_recall_part` returns. Left
    unset, `recall` says there is nothing to recall from. `canvas_series` is the callable
    `harness.studio_state.make_canvas_series` returns; left unset, no series
    counts as on the canvas. `canvas_cards` is the callable
    `harness.studio_state.make_canvas_cards` returns; left unset, only the
    cards drawn this turn are known to be on the canvas. `remove_cards` is the callable
    `harness.studio_state.make_remove_cards` returns; left unset, the tool
    says it is not available. `stated_scope` reads the turn's words for the
    licence a `fetch` window's `include` is computed from (`_licensed_window`);
    left unset, a typed turn the planner read no words of licenses none.
    """
    # One lock per turn, held by a make_charts call from its budget
    # check to its count, so concurrent calls draw one after another and each
    # is admitted on exact counts, and by remove_cards while it takes cards
    # off and drops them from the turn's drawn cards. An entry lasts while a
    # call holds its lock.
    chart_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

    # The future of each part's first fetch while it decides the part's
    # prices, by turn and part identity (`harness.price_gate.serve_part`): a
    # fetch of the part
    # issued meanwhile waits on it. An entry lasts while its fetch decides.
    deciding: dict[tuple[str, str], asyncio.Future[None]] = {}

    def _canvas_lock(call: OrchestratorCall) -> asyncio.Lock:
        lock = chart_locks.get(call.turn_id)
        if lock is None:
            lock = chart_locks[call.turn_id] = asyncio.Lock()
        return lock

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
        user explicitly asks to break down that side: "Who are Kenya's top 5 creditors?" is `{"variable": "external debt",
        "entities": [{"text": "Kenya", "role": "debtor"}], "open_roles":
        ["creditor"], "operations": [{"verb": "rank",
        "phrase": "top 5 creditors", "over": "origin"}]}`. With `share_of`,
        `variable` names the share's numerator measure alone, without the share
        wording (e.g. 'bilateral ODA'). A rank over place,
        category or year has no flow side. A worldwide country
        ranking is a rank `over` "place" with no entity. A donor or creditor
        ranking uses `origin`; a recipient or debtor ranking uses
        `destination`. A flow role may contain countries and organisations, so
        opening it does not restrict the entity type. A scoped country ranking
        keeps its scope: "top 5 African countries" keeps `{"text": "Africa",
        "members": true}`, and an explicitly named country stays an entity,
        independently of the ranking axis. Do not add "World" as a stand-in for
        an open population; retain it when the user asks for the World total.
        Two entities written alike stay two rows when each carries its `name`
        or `dcid`, never both: "aid from Congo to Congo" sends `{"text":
        "Congo", "role": "from", "name": "Democratic Republic of the Congo"}`
        and `{"text": "Congo", "role": "to", "name": "Republic of the Congo"}`,
        and an `entity_ambiguous` row is resent with the chosen candidate's
        `dcid`, keeping its `text` and `role`.

        A comparison of two categories of one measure ("health versus
        education aid") is one part per category, each with `separate:
        true`, and so is any other comparison sent as several parts;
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
        `category` (unresolved or absent) and a `reason` code saying why; a part refused because search could not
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
            return _invalid_arguments(
                call, "search", [({"loc": "parts", "type": "missing"}, _NOTHING_TO_SEARCH)]
            )
        if text is not None and parts and len(parts) > 1:
            logger.warning("orchestrator search: text with %d parts", len(parts))
            return _invalid_arguments(
                call, "search", [({"loc": "parts", "type": "too_long"}, _TEXT_WITH_PARTS)]
            )
        if text is not None and len(text) > MAX_RAW_QUERY_CHARS:
            logger.warning("orchestrator search: text of %d characters", len(text))
            return _invalid_arguments(
                call,
                "search",
                [({"loc": "text", "type": "string_too_long"}, _TEXT_TOO_LONG)],
            )
        spent = _spend(call, "search")
        if spent:
            return spent
        parts = parts or []
        # The user's words go through Search's raw-text door alone, or as the retry
        # this turn offered the part's measure; beside any other part, the part is
        # searched as sent, with the words beside it.
        raw_text = text is not None and (not parts or _text_offered(call.state, parts[0]))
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
            return _service_failed(exc.refusal, exc.refusal.get("message") or str(exc))
        # Search answers parts in the order asked, so a digest names the part
        # at its own position when the counts agree. When they do not, no
        # digest is tied to a part, and none records parties asked.
        digests = digest.get("part_digests") or []
        tied = len(parts) == len(digests)
        readings = store_search(
            call.state,
            digest,
            asked=[_asked_roles(part) for part in parts] if tied else [],
            held_open=[_open_roles(part) for part in parts] if tied else [],
            share_sides=[_share_sides(part) for part in parts] if tied else [],
        )
        if raw_text:
            _record_text_searched(call.state, parts)
        else:
            _offer_text_retries(call.state, parts, readings, tied=tied)
        _add_next_steps(readings)
        found: dict[str, Any] = {"kind": digest.get("kind") or "resolution", "parts": readings}
        if not readings:
            if digest.get("status") is not None:
                found["status"] = digest["status"]
            found["warnings"] = [w.get("message") for w in digest.get("warnings") or []]
            # A catalogue answer's reading and the documentation of each source it named.
            found.update({key: digest[key] for key in ("reading", "sources") if key in digest})
        # `graph_envelope`'s `skills`: every skill the result names, as
        # `{"id", "description"}`, most specific first.
        skills = digest.get("skills") or []
        if skills:
            found["skills"] = skills[:_SKILLS_SHOWN]
            if len(skills) > _SKILLS_SHOWN:
                found["more_skills"] = len(skills) - _SKILLS_SHOWN
        return found

    async def _fetch_once(  # noqa: PLR0911 -- one distinct refusal per way a fetch fails
        spec_id: str,
        call: OrchestratorCall,
        scope: FetchScope | None,
        stat_vars: Literal["sum", "separate"] | None,
        breakdown: Breakdown | None,
    ) -> _Fetched:
        """`fetch`, with the result naming the series `get_data` was called
        with where a price default served one (`_Fetched.series`)."""
        unavailable = (call.state.get(ORCHESTRATOR_UNAVAILABLE_KEY) or {}).get(spec_id)
        if unavailable is not None:
            return _Fetched(
                {
                    "spec_id": spec_id,
                    "refusal": f"This data was refused earlier this turn: {unavailable} Fetching "
                    "it again, with or without that option, does not answer the part that "
                    "needed it.",
                    "code": ToolErrorCode.CAPABILITY_UNAVAILABLE.value,
                },
                attach=False,
            )
        spent = _spend(call, "fetch")
        if spent:
            return _Fetched(spent, attach=False)
        # The arguments that shape the frame, kept on the reading so a chip
        # fetches the switched reading the same way.
        shaped: dict[str, Any] = {}
        if scope is not None:
            shaped["scope"] = scope.model_dump(exclude_none=True)
        if stat_vars is not None:
            shaped["stat_vars"] = stat_vars
        if breakdown is not None:
            shaped["breakdown"] = breakdown.model_dump()
        # The `get_data` arguments of the part, built once from the model's;
        # the licensed window below is their one edit.
        args: dict[str, Any] = {"spec_id": spec_id}
        if scope is not None:
            args["scope"] = scope.model_dump(exclude_none=True)
        # A stated reading wins, and a breakdown reads the family separately.
        # A spec a plan's step retrieved keeps the plan's reading; one a
        # search returned is read by the compiler's own family rule.
        reading = stat_vars or (
            "separate"
            if breakdown is not None
            else stored_mapping(call.state, ORCHESTRATOR_READINGS_KEY).get(spec_id)
        )
        block = _spec_block(call, spec_id)
        if block is None:
            try:
                block = await _recorded_block(definition_surface, spec_id)
            except (DefinitionNotResolvedError, PartNotResolvedError) as exc:
                logger.warning("fetch: no block for %s on record: %s", spec_id, exc)
                return _Fetched(_unresolved_refusal(spec_id, exc), attach=False)
            if block is not None:
                call.state[ORCHESTRATOR_SPECS_KEY] = with_blocks(
                    stored_mapping(call.state, ORCHESTRATOR_SPECS_KEY), {spec_id: block}
                )
        source = None
        if block:
            try:
                source = source_from_spec_block(block)
            except ValueError:
                logger.warning("fetch: spec block for %s is not readable as a source", spec_id)
        window = (
            scope.window
            if scope is not None and scope.window is not None
            else (((block or {}).get("definition") or {}).get("identity") or {}).get(
                "requested_window"
            )
        )
        window_note: dict[str, str] = {}
        if isinstance(window, Mapping):
            licensed, note = await _licensed_window(call, window, block, stated_scope)
            if licensed != window:
                args["scope"] = {**args.get("scope", {}), "window": licensed}
                shaped["scope"] = args["scope"]
            window_note = {"window_note": note} if note else {}
        if reading:
            args["stat_vars"] = reading
        elif source is not None and is_family(source):
            args["stat_vars"] = default_reading(source).value
        if breakdown is not None:
            args["breakdown"] = breakdown.model_dump()

        def answered_earlier(key: str) -> _Fetched | None:
            """The result of the fetch this turn that retrieved what `key`
            does, as this fetch's, `None` for none."""
            earlier = (call.state.get(_FETCHES_KEY) or {}).get(key)
            if earlier is None:
                return None
            # A plan may have returned these frames since. Handed out by
            # this fetch, they come from no plan step.
            forget_plan_steps(call.state, earlier.get("frames") or ())
            frames = stored_mapping(call.state, ORCHESTRATOR_FRAMES_KEY)
            # A refusal replayed names this fetch's unit, not the one kept
            # with it.
            kept = {k: v for k, v in earlier.items() if k != "unit_served"}
            found = (
                {**kept, "spec_id": spec_id, "same_data_as": earlier["spec_id"]}
                if earlier.get("refusal")
                else {
                    "spec_id": spec_id,
                    "summary": earlier["summary"],
                    **_period_note_entry(earlier),
                    **({"held": earlier["held"]} if earlier.get("held") else {}),
                    "frames": [{"frame": f, "view": frames[f]["view"]} for f in earlier["frames"]],
                    "same_data_as": earlier["spec_id"],
                    **window_note,
                }
            )
            return _Fetched(found, served=earlier.get("served"), args=shaped)

        # The part keeps its name in the result and on its reading. Its data
        # is read through the price gate, which reads the decision on its
        # prices before anything else (`harness.price_gate.serve_part`):
        # `get_data` gets the part as asked, or the series that serves it in
        # the unit decided.

        def read_earlier(sent: dict[str, Any], key_block: Mapping[str, Any] | None) -> Any:
            return answered_earlier(_fetch_key(sent, key_block))

        async def get_data(sent: dict[str, Any], seconds: float | None) -> dict[str, Any]:
            return await _within(executor(tool="get_data", args=sent), seconds)

        gated = await serve_part(
            call.state,
            part=spec_id,
            block=block,
            args=args,
            surface=definition_surface,
            get_data=get_data,
            block_of=lambda wanted: _spec_block(call, wanted),
            deciding=deciding,
            turn=call.turn_id,
            answered_earlier=read_earlier,
        )
        served_entry = gated.entry
        if gated.refusal is not None:
            return _Fetched(gated.refusal)
        if gated.replayed is not None:
            replayed: _Fetched = gated.replayed
            return replace(
                replayed,
                result={**replayed.result, **served_entry},
                series=gated.served.spec_id if gated.served is not None else None,
            )
        args = gated.args
        key = _fetch_key(args, gated.key_block)
        named = gated.served.spec_id if gated.served is not None else None
        if gated.error is not None:
            exc = gated.error
            if not isinstance(
                exc, MCPError | httpx2.TransportError | ToolSurfaceUnavailableError | TimeoutError
            ):
                raise exc
            logger.warning("fetch: get_data(%s) did not complete: %s", spec_id, exc, exc_info=exc)
            refused: dict[str, Any]
            if isinstance(exc, TimeoutError) or (
                isinstance(exc, MCPError) and exc.error.code == REQUEST_TIMEOUT
            ):
                refused = {
                    "spec_id": spec_id,
                    "refusal": "get_data ran past its deadline. Do not repeat the same "
                    "fetch unchanged: narrow it, or answer without this data.",
                    "code": HarnessCode.DEADLINE_EXCEEDED.value,
                }
            elif isinstance(exc, ToolSurfaceUnavailableError) and not exc.retryable:
                refused = {
                    "spec_id": spec_id,
                    "refusal": "get_data is not available on this server. Answer without "
                    "this data.",
                    "code": HarnessCode.TOOL_NOT_CONFIGURED.value,
                }
            else:
                refused = {
                    "spec_id": spec_id,
                    "refusal": "get_data could not reach data-mcp just now. Fetch it "
                    "again, or answer without this data.",
                    "code": HarnessCode.TRANSIENT_UNAVAILABLE.value,
                }
            return _Fetched({**refused, **served_entry})
        data = gated.data
        assert data is not None
        if data.get("outcome") == "ok" and data.get("rows") == 0:
            # A mint that served no observations is refused as `empty_result`.
            data = _empty_outcome(data)
        if data.get("outcome") != "ok":
            refusal = data.get("refusal") or {}
            refused = {
                "spec_id": spec_id,
                "refusal": refusal.get("message")
                or "get_data refused this fetch and gave no reason.",
                "code": refusal.get("code"),
            }
            refused.update({k: refusal[k] for k in ("retry_mode", "fix") if refusal.get(k)})
            # The part's own refusal: a series that refused was not returned.
            refused.update(served_entry)
            if refused["code"] == ToolErrorCode.CAPABILITY_UNAVAILABLE.value:
                call.state[ORCHESTRATOR_UNAVAILABLE_KEY] = {
                    **(call.state.get(ORCHESTRATOR_UNAVAILABLE_KEY) or {}),
                    spec_id: refused["refusal"],
                }
            elif refused["code"] == HarnessCode.EMPTY_RESULT:
                # Kept for the turn, so the same fetch again answers from here.
                call.state[_FETCHES_KEY] = {
                    **(call.state.get(_FETCHES_KEY) or {}),
                    key: refused,
                }
            # A series' refusal names the part, as its frames would.
            return _Fetched(refused, series=named)
        described: list[DescribedFrame] = []
        unavailable: list[str] = []
        for ref, store_ref in _stated_frames(data):
            view = await executor(tool="describe_frame", args={"frame_ref": ref})
            if view.get("outcome") == "ok":
                # The view the turn keeps names the part the model fetched,
                # as the result does (`fetch`).
                shown = view.get("view") or {}
                described.append(
                    (ref, _named_as(shown, named, spec_id) if named else shown, store_ref)
                )
            else:
                unavailable.append((view.get("refusal") or {}).get("message") or "not described")
        found: dict[str, Any] = {
            "spec_id": spec_id,
            "summary": data.get("summary"),
            **_period_note_entry(data),
            **_held_entry(surface, data),
            "frames": register_frames(call.state, described, fetch_args=args),
            **window_note,
            **served_entry,
        }
        if unavailable:
            found["frames_unavailable"] = unavailable
        else:
            fetches = dict(call.state.get(_FETCHES_KEY) or {})
            fetches[key] = {
                "spec_id": spec_id,
                "summary": found["summary"],
                **_period_note_entry(found),
                **({"held": found["held"]} if found.get("held") else {}),
                "frames": [entry["frame"] for entry in found["frames"]],
                **({"served": data["served"]} if data.get("served") else {}),
            }
            call.state[_FETCHES_KEY] = fetches
        return _Fetched(found, series=named, served=data.get("served"), args=shaped)

    async def fetch(
        spec_id: str,
        call: OrchestratorCall,
        scope: FetchScope | None = None,
        stat_vars: Literal["sum", "separate"] | None = None,
        breakdown: Breakdown | None = None,
    ) -> dict[str, Any]:
        """Retrieve the data behind a spec_id a search returned.

        `scope` narrows it to the places or period the user meant, or
        widens it. A family of
        indicators that adds up is retrieved as its total unless
        `stat_vars` says otherwise: "sum" for one total, "separate" for one
        series per indicator. `breakdown` totals the family within each
        code of one code system at one level, e.g. `{"code_system":
        "crsPurpose", "level": 0}` for aid by sector group.

        Returns a one-line summary and the frames the data landed in, each
        with an id to chart and a view listing its dimensions and their
        values, and a `period_note` when a newer year holds data, the year
        served is not the elected year, or a fuller earlier year is named, the
        `held` lines of partly reported or projected years the data holds, and a
        `window_note` when the window's `include` asked for years the user's
        words do not, which were left out, and `unit_served`, naming the unit
        served when the harness chose the prices; or
        a refusal with its `code` and reason, and the platform's
        `retry_mode` and `fix` (its details and the values to change to) when
        it gave them. The code `capability_unavailable` means this deployment
        cannot do what the call asked; `empty_result` means the data holds no
        observations for the places and period asked; `unit_not_served` means
        the data is served in one unit in this conversation and could not be
        fetched in it over this scope. A fetch of the same data
        as an earlier fetch this turn returns that fetch's result, with
        `same_data_as` naming its spec_id.
        """
        fetched = await _fetch_once(spec_id, call, scope, stat_vars, breakdown)
        # The one point a fetch returns: no surface the model reads names a
        # default's series, every mention of it naming the part.
        result = (
            _named_as(fetched.result, fetched.series, spec_id)
            if fetched.series is not None
            else fetched.result
        )
        if fetched.attach:
            _attach_fetch(call, result, served=fetched.served, args=fetched.args)
        return result

    def _canvas_series(call: OrchestratorCall) -> list[str]:
        """The ids of the series the cards on the canvas drew as the turn
        began: every series of every card, as `canvas_series` gives them.
        `make_charts` and `remove_cards`, the tools that change the canvas,
        each read it before they act, and the first read of a turn is kept
        for the rest of it."""
        held = call.state.get(_CANVAS_SERIES_KEY) or {}
        if held.get("turn") == call.turn_id:
            return held["ids"]
        ids = list(canvas_series()) if canvas_series is not None else []
        call.state[_CANVAS_SERIES_KEY] = {
            "turn": call.turn_id,
            "ids": ids,
        }
        return ids

    async def _card_result(
        chart: Chart,
        component: Mapping[str, Any],
        *,
        frame: Mapping[str, Any],
        select: Mapping[str, Any],
        on_canvas: list[str],
        cut: TopMembers | None,
    ) -> dict[str, Any]:
        """What a drawn card holds and the figures `chart` asks a reply to
        state of it (`harness.reply_figures.card_result`), from the drawn
        payload of `component`, a write reply's component or `_stored_card`.
        The rows of the frame the card draws (`_drawn_store_ref`) are read
        only for a name in `chart.state_values_for` that matches no series
        while some state no coordinates: the platform's summary lists the
        coordinates of twelve. The breakdown cells, and the place and party cells of
        the role columns, the series are labelled and named by read as their labels
        with their values after them (`common.reading.breakdown_labels`), read from their
        graph nodes before that match, and again only for the cells the frame's
        coordinates add. A read that fails or runs late leaves the values
        (`common.reading.breakdown_labels.label_cells`)."""
        payload = component.get("payload") or {}
        series = drawn_series(payload.get("component") or {}, component.get("fact_summary") or {})
        cells = series_cells(series)
        labels = await label_cells(
            cells,
            read_nodes=read_graph_nodes,
            entity_columns=entity_role_columns(column for column, _ in cells),
        )
        if unplaced_names(labelled(series, labels), chart.state_values_for, labels=labels):
            placed = await frame_work(
                _drawn_store_ref(payload, frame),
                functools.partial(
                    _coordinate_rows, series=series, select=select, view=frame["view"]
                ),
            )
            if placed:
                placed_cells = series_cells(placed)
                read = set(cells)
                added = [cell for cell in placed_cells if cell not in read]
                more = await label_cells(
                    added,
                    read_nodes=read_graph_nodes,
                    entity_columns=entity_role_columns(column for column, _ in placed_cells),
                )
                labels = CellLabels({**labels.labels, **more.labels})
                series = placed
        return card_result(
            labelled(series, labels),
            state_values_for=chart.state_values_for,
            state_span=chart.state_span,
            state_period=chart.state_period,
            on_canvas=on_canvas,
            cut=cut,
            labels=labels,
        )

    async def _stored_card(component_id: str) -> dict[str, Any] | None:
        """The card `component_id` as the platform holds its head revision
        (`describe_component`), shaped as a write reply's component: its
        revision, resolved payload and fact summary. None when the read
        fails or carries no resolved payload."""
        try:
            described = await executor(
                tool="describe_component", args={"component_id": component_id}
            )
        except Exception:
            logger.exception("make_charts: reading back card %r failed", component_id)
            return None
        payload = described.get("resolved_payload")
        body = described.get("component_body")
        if (
            described.get("outcome") != "ok"
            or not isinstance(payload, dict)
            or not isinstance(payload.get("component"), dict)
            or not isinstance(body, dict)
        ):
            return None
        return {
            "revision": body.get("revision"),
            "payload": payload,
            "fact_summary": body.get("fact_summary") or {},
        }

    async def _card_entry(
        chart: Chart,
        component: Mapping[str, Any],
        *,
        title: str,
        frame: Mapping[str, Any],
        select: Mapping[str, Any],
        on_canvas: list[str],
        cut: TopMembers | None,
        whole: str | None,
        window_dropped: bool,
    ) -> dict[str, Any]:
        """What `make_charts` returns of a card on the canvas: its title,
        `_card_result` and a note of the `whole` its title leaves out, on
        a cut card of what the cut leaves out, and on a card whose
        `latest_periods` were left out (`window_dropped`) why."""
        try:
            held = await _card_result(
                chart, component, frame=frame, select=select, on_canvas=on_canvas, cut=cut
            )
        except Exception:
            # The card is on the canvas, so only what a reply may state of
            # it is lost, and the charts after it are still drawn.
            logger.exception("make_charts: reading the figures of %r failed", title)
            held = _figures_unread()
        entry = {"title": title, **held}
        notes = [
            *([] if whole is None else [_whole_note(whole)]),
            *([] if cut is None else [_cut_note(cut)]),
            *([_window_note(frame)] if window_dropped else []),
        ]
        if notes:
            entry["note"] = " ".join(notes)
        return entry

    async def _draw(charts: list[Chart], call: OrchestratorCall) -> list[dict[str, Any]]:
        """Draw `charts`, up to `MAX_CHARTS_PER_CALL`, and count the call as one
        that drew or read a chart or one that did neither. A chart whose card
        is on the canvas, drawn this turn or an earlier one, is not drawn
        again: its figures are read from the card's head revision
        (`_stored_card`), and a card that cannot be read is refused."""
        frames = stored_mapping(call.state, ORCHESTRATOR_FRAMES_KEY)
        # The frames whose change a plan computed as a frame of its own, which a
        # card on that frame states (`register_frames`' `change_of`).
        changed = {entry["change_of"] for entry in frames.values() if entry.get("change_of")}
        on_canvas = _canvas_series(call)
        held_cards = call.state.get(_DRAWN_CARDS_KEY) or {}
        held_drawn: dict[str, dict[str, Any]] = (
            dict(held_cards["drawn"]) if held_cards.get("turn") == call.turn_id else {}
        )
        canvas = {
            _card_identity(card["intent"]): {
                "component_id": card["component_id"],
                "revision": card["revision"],
            }
            for card in (canvas_cards() if canvas_cards is not None else [])
        }
        drawn: list[dict[str, Any]] = []
        landed = read = False

        def _remember_drawn(identity: str, card: dict[str, Any]) -> None:
            """Record `card` as drawn for `identity` this turn."""
            held_drawn[identity] = card
            call.state[_DRAWN_CARDS_KEY] = {
                "turn": call.turn_id,
                "drawn": held_drawn,
            }

        def _unreadable_entry(chart: Chart, *, later: bool) -> dict[str, Any]:
            """The entry of a chart whose stored card the harness cannot read.
            `later` is whether the call asked for charts after it, which are
            skipped."""
            return _not_drawn(
                chart,
                "the platform stored this chart but DFO could not read it back, "
                "so it is not on the canvas. This is a fault inside DFO, not in "
                "the call's arguments: drawing this chart again meets the same "
                "fault"
                + (", and the charts after it in this call were not drawn" if later else "")
                + ". Do not replace it with other data; tell the user this chart "
                "could not be shown.",
                code=HarnessCode.STORED_CARD_UNREADABLE,
            )

        async def _place(
            chart: Chart,
            frame: Mapping[str, Any],
            *,
            subject: str,
            whole: str | None,
            decided: ChartIntent,
            own: dict[str, Any],
            later: bool,
            change_drawn: bool = False,
        ) -> tuple[dict[str, Any], bool]:
            """Title the card `decide` gave for `chart` and write it, or read the
            card on the canvas that already draws it, a stat card's with or without
            its change (`_unchanged_intent`). A stat card on a frame whose change a
            plan computed as a frame of its own (`change_drawn`) is written without
            its change. A stat card whose change the platform refuses
            (`harness.chart_intent.change_refused`) is written once more without
            it. A refused write of a
            select other than the model's own (`own`), a cut or the select
            written for `{}`, carries it as `written_select`, so the model reads
            the platform's refusal against the select it judged.

            Returns:
                The chart's `make_charts` entry, and whether the charts after it
                are left undrawn: after a write that raised and may have stored it, and
                after a stored card the harness cannot read.
            """
            nonlocal landed, read
            select, cut = decided.select, decided.cut
            title, untitled = _card_title(subject, whole=whole, period=decided.period, cut=cut)
            intent: dict[str, Any] = {
                "type": chart.type,
                "frame_ref": frame["ref"],
                "select": select,
                "title": title,
            }
            if decided.window is not None:
                intent["window"] = decided.window
            if decided.order is not None:
                intent["order"] = decided.order
            if decided.change is not None:
                intent["change"] = decided.change
            # The same card with no change, which a card drawn before stat cards
            # stated one, or written again without a change the platform refused,
            # draws.
            unchanged = None if decided.change is None else _unchanged_intent(intent, decided)
            # The same card under the other choice of change, which the canvas
            # may hold for it.
            other = unchanged
            if change_drawn and unchanged is not None:
                # A card of the frame's change states it, so this card is written
                # with none, and the card drawn with the change before the plan
                # computed it is this card.
                intent, other, unchanged = unchanged, intent, None
            identity = _card_identity(intent)
            held = held_drawn.get(identity) or canvas.get(identity)
            if held is None and other is not None:
                alias = _card_identity(other)
                held = held_drawn.get(alias) or canvas.get(alias)
            # An earlier write of this card stored one the harness cannot read,
            # and another write would stack a second orphan.
            unreadable = held is not None and bool(held.get("unreadable"))
            stored = (
                None if held is None or unreadable else await _stored_card(held["component_id"])
            )
            if held is not None and stored is None:
                # The canvas holds this card, so another write would stack a copy.
                return (
                    _unreadable_entry(chart, later=later)
                    if unreadable
                    else _not_drawn(
                        chart,
                        "This card is already on the canvas, and its figures could "
                        "not be read back. No copy was drawn; state no value of it "
                        "in the reply.",
                        code=HarnessCode.FIGURES_UNREAD,
                    ),
                    unreadable,
                )
            # A card revised since it was drawn no longer draws this intent.
            if held is not None and stored is not None and stored["revision"] == held["revision"]:
                read = True
                entry = await _card_entry(
                    chart,
                    stored,
                    title=title,
                    frame=frame,
                    select=select,
                    on_canvas=on_canvas,
                    cut=cut,
                    whole=untitled,
                    window_dropped=decided.window_dropped is not None,
                )
                return (
                    entry
                    | {
                        "already_on_canvas": (
                            "This card is already on the canvas, and no copy was "
                            "drawn. Its reply_figures are those this call asks for; "
                            "draw a chart again only with a different kind, frame, "
                            "select or period."
                        )
                    },
                    False,
                )
            try:
                written = await executor(tool="write_component", args={"intent": intent})
                component = written.get("component") if written.get("outcome") == "ok" else None
                refusal = written.get("refusal") or {}
                if (
                    component is None
                    and unchanged is not None
                    and change_refused(
                        code=refusal.get("code"),
                        pointer_root=pointer_root(refusal.get("pointer")),
                        window=intent.get("window"),
                    )
                ):
                    # The platform judged the change DFO asked for, and the card
                    # is drawn without it, remembered as the card it then is.
                    logger.warning(
                        "make_charts: the platform refused the change of %r (%s at %s); "
                        "writing it with none",
                        title,
                        refusal.get("code"),
                        refusal.get("pointer"),
                    )
                    # The retry's write alone stands for the card, so Activity
                    # shows no failure for this one.
                    supersede = getattr(executor, "supersede_write", None)
                    if supersede is not None:
                        supersede(written)
                    intent, identity = unchanged, _card_identity(unchanged)
                    written = await executor(tool="write_component", args={"intent": intent})
                    component = written.get("component") if written.get("outcome") == "ok" else None
                    refusal = written.get("refusal") or {}
                if component is None:
                    if refusal.get("code") == HarnessCode.STORED_CARD_UNREADABLE:
                        # The platform holds this card and the canvas lacks it,
                        # so the charts after it are left undrawn.
                        _remember_drawn(
                            identity,
                            {"component_id": refusal.get("component_id"), "unreadable": True},
                        )
                        return _unreadable_entry(chart, later=later), True
                    failed = _not_drawn(
                        chart,
                        refusal.get("message") or "the platform refused it",
                        refusal=refusal,
                    )
                    # presentation-mcp's `fix`: the values the platform would
                    # accept, as `label (ref)`, for the retry's select.
                    if refusal.get("advice"):
                        failed["advice"] = refusal["advice"]
                    # A select equal to the model's own in the form the platform stores,
                    # sorted, without repeats and each value as text (`same_select`),
                    # selects what it judged.
                    if not same_select(own, select):
                        failed["written_select"] = select
                    return failed, False
                land = getattr(executor, "land_component", None)
                if land is not None:
                    land(component, plan_step=frame_plan_ref(frame))
            except Exception as error:
                # Charts already drawn stay on the canvas and in the result.
                # A write that timed out may still have stored this chart,
                # so the model is told not to draw it again.
                logger.exception("make_charts: drawing %r failed", chart.title)
                return (
                    _not_drawn(
                        chart,
                        f"drawing it failed inside DFO ({type(error).__name__})"
                        + (", and the charts after it in this call were not drawn" if later else "")
                        + ". Do not draw this chart again: it may be on the canvas already.",
                        code=HarnessCode.WRITE_UNCONFIRMED,
                    ),
                    True,
                )
            landed = True
            entry = await _card_entry(
                chart,
                component,
                title=title,
                frame=frame,
                select=select,
                on_canvas=on_canvas,
                cut=cut,
                whole=untitled,
                window_dropped=decided.window_dropped is not None,
            )
            _remember_drawn(
                identity,
                {
                    "component_id": component["component_id"],
                    "revision": component["revision"],
                    **({"cut": True} if cut is not None else {}),
                },
            )
            return entry, False

        entered = None
        try:
            attempted = charts[:MAX_CHARTS_PER_CALL]
            for index, chart in enumerate(attempted):
                if call.call_id is not None:
                    token = current_chart_entry.set((call.call_id, index))
                    entered = entered or token
                later = index < len(attempted) - 1
                frame = frames.get(chart.frame)
                if frame is None:
                    drawn.append(
                        _not_drawn(
                            chart,
                            f"unknown frame {chart.frame!r}: name a frame a fetch of this "
                            "turn returned",
                            code=HarnessCode.FRAME_UNKNOWN,
                        )
                    )
                    continue
                # A title the model copied from a card already cut loses that
                # suffix, and one copied from a card of shares everything from
                # the whole's clause on, its period included, so the card's own
                # suffixes are the only ones.
                subject = _CUT_SUFFIX.sub("", chart.title)
                if (whole := frame.get("whole")) is not None:
                    subject = subject.partition(_whole_clause(whole))[0]
                if (refusal := _title_refusal(subject, frame["view"])) is not None:
                    drawn.append(_not_drawn(chart, refusal["message"], refusal=refusal))
                    continue
                try:
                    select = json.loads(chart.select_json)
                except json.JSONDecodeError:
                    drawn.append(
                        _not_drawn(
                            chart,
                            "select_json is not valid JSON: write it as one JSON object",
                            code=HarnessCode.SELECT_INVALID,
                        )
                    )
                    continue
                own = select
                request = _chart_request(chart, own)
                try:
                    decided = await _decided(chart, request, frame, call.state, executor)
                except Exception:
                    # A fault placing this chart leaves the charts drawn before
                    # it on the canvas and the ones after it still to try.
                    logger.exception("placing a %s on %s failed", chart.type, frame["ref"])
                    drawn.append(_not_drawn(chart, PLACEMENT_FAULT))
                    continue
                if isinstance(decided, ChartRefusal):
                    refusal = decided.refusal
                    drawn.append(_not_drawn(chart, refusal["message"], refusal=refusal))
                    continue
                assert isinstance(decided, ChartIntent)  # only a refusal stage keeps a refusal
                entry, stop = await _place(
                    chart,
                    frame,
                    subject=subject,
                    whole=whole,
                    decided=decided,
                    own=own,
                    later=later,
                    change_drawn=chart.frame in changed,
                )
                drawn.append(entry)
                if stop:
                    break
        finally:
            if entered is not None:
                current_chart_entry.reset(entered)
            # After the awaits, so the counts are read afresh. The `finally`
            # covers cancellation and anything raised outside the per-chart
            # `try`. A failed write is caught above. A call that read a card
            # on the canvas gave figures, so it counts as one that drew.
            count_call(call.state, "make_charts" if landed or read else "make_charts_failed")
        return drawn

    async def make_charts(charts: list[Chart], call: OrchestratorCall) -> dict[str, Any]:
        """Draw charts on the user's canvas.

        Returns for each chart drawn what it holds and its reply_figures, or
        why it could not be drawn and, when the platform names them, the
        values it would accept. A chart refused for a select written in place
        of yours (a cut to its largest members or the select
        written for {}) carries that select as written_select: the
        refusal is about it. A chart drawn whose values could not be read
        back says so under the code `figures_unread`.
        """
        async with _canvas_lock(call):
            spent = _charts_spent(call)
            if spent:
                return spent
            if not charts:
                count_call(call.state, "make_charts_failed")
                return _failed(
                    HarnessCode.TOOL_ARGUMENTS_INVALID,
                    "make_charts needs at least one chart. It only adds charts; it "
                    "cannot remove or clear cards on the canvas. Nothing changed.",
                )
            with frame_reads_once():
                drawn = await _draw(charts, call)
        result: dict[str, Any] = {"charts": drawn}
        if len(charts) > MAX_CHARTS_PER_CALL:
            result["not_drawn"] = (
                f"{len(charts) - MAX_CHARTS_PER_CALL} charts past the "
                f"{MAX_CHARTS_PER_CALL} one call may draw"
            )
        return result

    def ask_user(questions: list[AskQuestion], call: OrchestratorCall) -> dict[str, Any]:
        """Ask the user one to three questions before going on, with the likely
        answers to each. The user sees them together in one pause and answers
        each by picking an option, writing their own answer, or leaving it to
        you.

        Ask only what changes the answer. Each question offers at least one
        option. An option for one of a part's candidates carries the spec_id
        the search result gives it, and the answer names that spec_id when
        the user picks it. Each spec_id goes on one option. A unit question
        names its part in `unit_of`, and its answers are filled in for you.
        Set `multi_select` when several answers can hold together; its options
        are labels only, with no spec_id.
        End your turn after calling ask_user. Every answer comes back as this
        call's result.
        """
        parts = open_parts(call.state)
        forms = prices_forms(call.state)
        questions = [prices_question(question, parts, forms) for question in questions]
        blocks = stored_mapping(call.state, ORCHESTRATOR_SPECS_KEY)
        refused = _questions_refusal(
            questions,
            _named_spec_ids(call),
            parts,
            {part: measure_key(blocks[part]) for part in parts if part in blocks},
            unit_asks(questions, call.state),
        )
        if refused:
            return refused
        spent = _spend(call, "ask_user")
        if spent:
            return spent
        return _pend(call, PendingAsk(questions=list(questions)))

    def plan(brief: str, asks: list[AskedOutput], call: OrchestratorCall) -> dict[str, Any]:
        """Hand a question to the planner, which builds a plan that
        constructs the answer from the data. The user approves the plan
        before it runs.

        `brief` is the whole question in full: every measure and place, and
        the period the user named. When the user named none, say so, with
        the year you chose if you chose one. The years a source holds are
        not the question's period. `asks` lists each output the user asked
        for, one per entry, in the user's terms: a number, a ranking, a
        chart, a comparison; at least one and at most six, each one short line. One figure
        the user asked for across several years is an ask of its own that
        sets `across_years`: "the total between 2010 and the latest" is one
        cumulative number beside the yearly figures. A view added to help
        read the answer is not an ask. The planner answers or declines each
        ask, so an output left off the list can drop out of the plan
        unnoticed.
        Each ask is `{"text", "by", "over", "across_years"}`. Every party a
        search this turn held open goes in some ask's `by` or `over`, and the
        plan keeps the parties each ask lists in `by` together in one output.
        End your turn after calling it; the plan's result comes back as this
        call's result.
        """
        pinned = call.state.get(ORCHESTRATOR_GIVEN_BACK_ASKS_KEY)
        if pinned and pinned.get("asks"):
            # The call `plan_done` gave back after a stop may change the brief
            # only, so the plan keeps the stopped plan's asks in the words the
            # user asked them in, and the asks sent here are not read.
            spent = _spend(call, "plan")
            if spent:
                return spent
            return _pend(call, PendingPlan.model_validate({**pinned, "brief": brief}))
        texts = [ask.text for ask in asks]
        refused = _asks_refusal(texts) or _breakdowns_missing(call, asks)
        if refused:
            return refused
        spent = _spend(call, "plan")
        if spent:
            return spent
        return _pend(
            call,
            PendingPlan(
                brief=brief,
                asks=[text.strip() for text in texts],
                ask_breakdowns=_ask_breakdowns(asks),
                asks_across_years=_asks_across_years(asks),
            ),
        )

    async def read_skill(arguments: dict[str, Any], call: OrchestratorCall) -> dict[str, Any]:
        """data-mcp's `get_skill` text for one call, or the refusal's message.

        A call that does not complete, `compiler.surface`'s per-tool timeout or
        an unreachable data-mcp, is an error the model may retry, as
        `planner.skills` answers the planner, so the turn goes on. One its
        raise site marked not `retryable` answers as a server with no skills.
        """
        reads_file = "path" in arguments
        spent = _spend(
            call,
            "get_skill_file" if reads_file else "get_skill",
            named="get_skill reading a file" if reads_file else "get_skill reading a first page",
        )
        if spent:
            return spent
        if surface is None:
            return _failed(
                HarnessCode.TOOL_NOT_CONFIGURED, "skills are not available on this server"
            )
        try:
            result = await surface.call_tool(op=GET_SKILL, arguments=arguments)
        except ToolSurfaceUnavailableError as exc:
            logger.warning(
                "orchestrator %s(%s) did not complete: %s", GET_SKILL, dict(arguments), exc
            )
            if not exc.retryable:
                return _failed(
                    HarnessCode.TOOL_NOT_CONFIGURED, "skills are not available on this server"
                )
            return _failed(
                HarnessCode.TRANSIENT_UNAVAILABLE,
                f"{GET_SKILL} could not reach data-mcp just now. Call it again, or answer "
                "without this skill.",
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
            )
        if result.is_error:
            body = result.structured_content or {}
            return _service_failed(
                body, str(body.get("message") or result.text or "the skill could not be loaded")
            )
        return {"skill": result.text}

    async def get_skill(
        skill_id: Annotated[str, Field(description="The id of a skill a search result named.")],
        call: OrchestratorCall,
        path: Annotated[
            str | None,
            Field(
                description="A file's path exactly as the list gives it, or SKILL.md. A file "
                "refused as not found is not retried under a guessed path."
            ),
        ] = None,
        offset: Annotated[
            int, Field(description="Where a page starts: 0, or the offset a closing line names.")
        ] = 0,
        digest: Annotated[
            str | None, Field(description="The digest a closing line names, on a continuation.")
        ] = None,
    ) -> dict[str, Any]:
        """Load a skill a search result named: the definitions, caveats and
        methods an answer in its domain rests on. Returns the first page of
        the skill's text and the files it links, or with `path` one of those
        files, a page at a time."""
        arguments: dict[str, Any] = {"skill_id": skill_id}
        if path is not None:
            arguments["path"] = path
        if offset:
            arguments["offset"] = offset
        if digest is not None:
            arguments["digest"] = digest
        return await read_skill(arguments, call)

    async def explain_dfo() -> dict[str, Any]:
        """What the Development Finance Observatory is and what this assistant
        can do, in general. Whether DFO has data on a topic or a measure is
        a data question, answered by searching for it; which datasets it
        holds, `sources` lists. Returns DFO's own
        description and `counts`, its whole-catalogue totals; quote a count
        only from `counts`. Or returns an error saying why the description
        could not be read, which you pass on plainly."""
        faq, counts = await asyncio.gather(read_dfo_faq(dfo_faq_surface), read_counts())
        if isinstance(faq, DfoFaqUnavailable):
            if faq.reply == CANNOT_DESCRIBE_DFO:
                return _failed(HarnessCode.TOOL_NOT_CONFIGURED, faq.reply)
            return _failed(
                HarnessCode.TRANSIENT_UNAVAILABLE,
                faq.reply,
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
            )
        return {"explainer": faq, "counts": counts}

    async def sources(
        call: OrchestratorCall,
        ref: Annotated[
            str | None,
            Field(
                description="A dataset's ref as the catalogue lists it, for its documentation; "
                "leave unset for the catalogue."
            ),
        ] = None,
    ) -> dict[str, Any]:
        """The datasets DFO holds, or how one of them is made.

        With no `ref`, returns `catalogue`: every dataset DFO holds, grouped
        under the publisher DFO reads it from, with its ref, years and
        cadence. It shows each dataset under one name, so an acronym or
        another title the user gave may not appear in it while DFO holds
        that dataset, and it names no dataset's original publisher, so a
        publisher it does not list may still reach DFO through another. A
        catalogue returned with `cut` true leaves datasets out. With
        a `ref` from the catalogue, returns `documentation`: what the dataset
        is, who publishes it, its coverage and how DFO transforms it. Or
        returns an error saying why it could not be read, which you pass on
        plainly."""
        if dfo_faq_surface is None:
            return _failed(
                HarnessCode.TOOL_NOT_CONFIGURED, "the source catalogue is not available here"
            )
        # Every call counts, a transient failure and its retry included, so a
        # model that keeps retrying is stopped. The budget holds the catalogue,
        # one retry and one documentation read.
        if spent := _spend(call, "sources"):
            return spent
        arguments = {} if ref is None else {"ref": ref}
        try:
            result = await dfo_faq_surface.call_tool(op=SOURCES, arguments=arguments)
        except ToolSurfaceUnavailableError as exc:
            logger.warning("orchestrator sources(%s) did not complete: %s", arguments, exc)
            if not exc.retryable:
                return _failed(
                    HarnessCode.TOOL_NOT_CONFIGURED, "the source catalogue is not available here"
                )
            return _failed(
                HarnessCode.TRANSIENT_UNAVAILABLE,
                "The source catalogue could not be read just now. Call sources again, or "
                "answer without it.",
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
            )
        if result.is_error:
            body = result.structured_content or {}
            return _service_failed(
                body, str(body.get("message") or result.text or "the catalogue could not be read")
            )
        answer: dict[str, Any] = {"catalogue" if ref is None else "documentation": result.text}
        if ref is None and (result.structured_content or {}).get("cut"):
            answer["cut"] = True
        return answer

    async def recall(
        part: RecallPart,
        call: OrchestratorCall,
        turn: int | None = None,
        component_id: str | None = None,
    ) -> dict[str, Any]:
        """Read back, in full, what an earlier turn of this conversation did:
        every source and decision of a plan, what a search read, or the
        user's canvas.

        `part`: "plan" for the plan records of a turn, "readings" for the
        search readings of a turn, "canvas" for the conversation's cards, or,
        with `component_id`, that one card's stored entry. The canvas listing
        ranks cards by the turn that drew them and holds no card's place on
        the canvas. Each card it lists names its `turn`:
        - `blocks`: cards in full with their facts, while places remain:
          this turn's cards on the canvas, then the pinned ones, then the
          other cards on the canvas, newest turn first.
        - `titles`: the next cards of those three groups, by id, title and
          type.
        - `off_canvas`: cards off the canvas by id, title and type, a whole
          turn at a time, this turn's first, then newest turn first.
        - `counted`: for each turn with cards no list holds, how many are on
          the canvas (`on_canvas`) and how many off it (`off_canvas`).
        - `counted_rest`: the same two counts for older turns' cards and
          cards of no recorded turn.
        For a plan or readings, `turn` is the turn's number as the
        conversation digest counts them; leave it out for the newest turn
        that has the part. A target that does not exist is refused with the
        values that do.
        """
        listing = part == "canvas" and component_id is None
        spent = _spend(call, "recall_canvas" if listing else "recall")
        if spent:
            return spent
        if recall_part is None:
            return _failed(
                HarnessCode.TOOL_NOT_CONFIGURED, "recall is not available on this server"
            )
        try:
            return await recall_part(part=part, turn=turn, component_id=component_id)
        except RecallRefusedError as exc:
            return {
                "refusal": str(exc),
                "code": ToolErrorCode.REQUEST_INVALID.value,
                "legal": exc.legal,
            }

    def _forget_drawn(call: OrchestratorCall, removed: list[str]) -> None:
        """Drop the cards `removed` took off from the turn's drawn cards, so a
        later `make_charts` of one draws it again."""
        held = call.state.get(_DRAWN_CARDS_KEY) or {}
        if not removed or held.get("turn") != call.turn_id:
            return
        gone = set(removed)
        call.state[_DRAWN_CARDS_KEY] = {
            "turn": call.turn_id,
            "drawn": {
                identity: card
                for identity, card in held["drawn"].items()
                if card["component_id"] not in gone
            },
        }

    async def remove_cards_tool(
        call: OrchestratorCall,
        component_ids: list[str] | None = None,
        all_cards: bool = False,
    ) -> dict[str, Any]:
        """Take cards off the user's canvas, when the conversation has moved to
        another subject or the user asks for cards to go.

        `component_ids` names the cards to take off, by the component ids the
        canvas lists; set `all_cards` to take off every card the user has
        not pinned. A pinned card stays on the canvas, since only the user
        unpins it. Returns the ids taken off and, as `kept_pinned`, the
        pinned cards left in place, with each one's title under `titles`; a
        named card already off the canvas
        needs nothing and is named back as `already_off`, and an id this
        conversation never held is named back as `not_in_conversation`. When
        nothing came off, `note` says what each named id met.
        """
        spent = _spend(call, "remove_cards")
        if spent:
            return spent
        if remove_cards is None:
            return _failed(
                HarnessCode.TOOL_NOT_CONFIGURED, "removing cards is not available on this server"
            )
        if not component_ids and not all_cards:
            return _failed(
                HarnessCode.TOOL_ARGUMENTS_INVALID,
                "Name the cards to take off, or set all_cards. Nothing changed.",
            )
        _canvas_series(call)
        async with _canvas_lock(call):
            removed, missing, kept_pinned, titles = await remove_cards(
                component_ids=component_ids or [], all_cards=all_cards
            )
            _forget_drawn(call, removed)
        named = component_ids or []
        if not all_cards and missing and len(missing) == len(dict.fromkeys(named)):
            return _failed(
                HarnessCode.CARD_NOT_FOUND,
                "No card of this conversation has those ids. Nothing changed.",
            )
        # Each named id once, in the order named.
        settled = {*removed, *kept_pinned, *missing}
        already_off = [cid for cid in dict.fromkeys(named) if cid not in settled]
        answer: dict[str, Any] = {"removed": removed} | {
            key: ids
            for key, ids in (
                ("kept_pinned", kept_pinned),
                ("already_off", already_off),
                ("not_in_conversation", missing),
            )
            if ids
        }
        if removed or kept_pinned:
            answer["titles"] = {cid: titles[cid] for cid in [*removed, *kept_pinned]}
        if not removed:
            answer["note"] = _nothing_removed_note(
                named,
                kept_pinned=kept_pinned,
                already_off=already_off,
                missing=missing,
                all_cards=all_cards,
            )
        return answer

    remove_cards_tool.__name__ = "remove_cards"

    return [
        _validated_arguments(search, hints=_SEARCH_ARGUMENT_HINTS),
        *(
            _validated_arguments(tool)
            for tool in (
                fetch,
                make_charts,
                ask_user,
                plan,
                get_skill,
                explain_dfo,
                sources,
                recall,
                remove_cards_tool,
            )
        ),
    ]


__all__ = [
    "TOOL_NAMES",
    "Chart",
    "Resolver",
    "build_orchestrator_tools",
]
