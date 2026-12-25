"""The `search` tool: data-mcp's wrapper over dfo-apis' `/v2` answer route.

A conjunction arrives already split into `parts`, one per variable asked
for. `data_mcp.search.answer_route` writes the answer request from them, asks
the route, and shapes the result: the digest in `content`, a small model-facing
answer in `structuredContent`, and the `/v2` answer in `_meta` under
`SEARCH_ANSWER_META_KEY` (see `data_mcp.search.result`). A caller in a
conversation sends a `SearchContext` in the request's `_meta`, which the answer
request carries as its `context` when `Settings.search_sends_conversation_context`
is on. Rendering the digest lives in `data_mcp.search.digest` and
`data_mcp.search.digest_v2`.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Self

from common.mcp.meta_keys import SEARCH_CONTEXT_META_KEY
from common.mcp.refusal import shape_mismatch_detail
from common.telemetry.mcp_middleware import call_meta
from fastmcp.tools import ToolResult
from opentelemetry import trace
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from data_mcp.refusals.refusal import ToolRefusal, to_tool_result
from data_mcp.search import answer_route
from data_mcp.search.digest import render
from data_mcp.search.digest_v2 import collect_v2
from data_mcp.search.scope import ScopeEntry
from data_mcp.settings import settings

logger = logging.getLogger(__name__)

# The deployment's published parsed-door limits.
MAX_PARTS = 6
_MAX_PART_ENTITIES = 16
_MAX_VARIABLE_CHARS = 200
_MAX_ENTITY_TEXT_CHARS = 128
_MAX_ROLE_CHARS = 64
_MAX_TIME_CHARS = 100
_MAX_UNIT_CHARS = 100
_MAX_SOURCE_CODE_CHARS = 64
_MAX_PART_SOURCES = 8
_MAX_SOURCE_TEXT_CHARS = 120
_MAX_SOURCE_REF_CHARS = 200

# How a question's words divide into parts, sent to the model as this tool's `parts`
# description and in the harness orchestrator's instruction
# (`harness.agents.orchestrator.instructions`).
SEARCH_PARTS_RULE = (
    "One part per measured variable. Sectors, donors or recipients the user wants as one "
    'amount ("health and education together", "Germany and France combined") go in one '
    'part naming them all. A share of that amount is two parts: "health and education '
    'aid" from Germany, and the same from all donors. A figure for each ("a share of '
    'each", "health compared with education", "side by side") is one part per category, '
    "each with `separate: true`, as is every part of any other comparison sent as "
    "several parts."
)

# The wall-clock budget for one call to the Search API's resolve route, retries
# included. It sits above `Settings.upstream_read_timeout_s` (50 s, itself above
# apis' 45 s search deadline) and below the harness's 60 s `search` call
# timeout (`harness.pipeline.surface.capabilities`), so a slow search ends here with apis' own
# refusal or a typed transport refusal before the harness gives up on it.
SEARCH_CALL_BUDGET_S = 55.0

# The time phrases the parsed door binds. A phrase outside these draws a
# `time_text_not_parsed` warning, so the `time` description lists them.
TIME_FORMS = (
    "YYYY",
    "YYYY to YYYY",
    "since YYYY",
    "between YYYY and the latest",
    "latest",
)


class SearchEntity(BaseModel):
    """One entity mentioned in a part, with an optional relational phrase.

    `name` or `dcid` says which entity `text` means, so two entities whose
    words are alike ("aid from Congo to Congo") stay two rows. Search refuses
    a row carrying both with `request_invalid`, so the model refuses it first.
    """

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        min_length=1,
        max_length=_MAX_ENTITY_TEXT_CHARS,
        description="the entity's text as spoken, e.g. 'France'",
    )
    role: str | None = Field(
        default=None,
        min_length=1,
        max_length=_MAX_ROLE_CHARS,
        description=("the relational phrase, matched against a fixed lexicon, e.g. 'from', 'to'"),
    )
    members: bool | None = Field(
        default=None,
        description=(
            "true when `text` names a set of places (a continent, a subregion, or a group "
            "such as the European Union) and the ask is for each member on its own: "
            "'African countries' is {text: 'Africa', members: true}. Leave unset for the "
            "set as one place: 'Africa' is {text: 'Africa'}"
        ),
    )
    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=_MAX_ENTITY_TEXT_CHARS,
        description=(
            "the entity's full name, when `text` could name more than one entity: "
            "'aid from Congo to Congo' sends {text: 'Congo', name: 'Republic of the "
            "Congo'}. Leave unset beside `dcid`"
        ),
    )
    dcid: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "the graph dcid of the entity `text` names, e.g. 'country/COG', as a "
            "search refusal's candidate lists it. Leave unset beside `name`"
        ),
    )

    @model_validator(mode="after")
    def _name_or_dcid(self) -> Self:
        if self.name is not None and self.dcid is not None:
            raise ValueError("set name or dcid, not both: a dcid already names the entity")
        return self


class SearchSource(BaseModel):
    """One publisher or dataset the user named for a part, to read from or to leave out."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        min_length=1,
        max_length=_MAX_SOURCE_TEXT_CHARS,
        description="the source's name as the user said it, e.g. 'IDS' or 'the OECD'",
    )
    ref: str | None = Field(
        default=None,
        min_length=1,
        max_length=_MAX_SOURCE_REF_CHARS,
        description=(
            "the reference of a source candidate the user chose from a source_ambiguous "
            "response; keep its original text and exclude flag, and set this to select "
            "that exact candidate instead of matching the text again"
        ),
    )
    exclude: bool = Field(
        default=False,
        description=(
            "true when the user asks to leave this source out, as in 'not from CRS' or "
            "'excluding IMF data'"
        ),
    )


class SearchPart(BaseModel):
    """One variable ask within the request, with its own entities, time, unit, and sources."""

    model_config = ConfigDict(extra="forbid")

    variable: str = Field(
        min_length=1,
        max_length=_MAX_VARIABLE_CHARS,
        description=(
            "what is measured, in the user's words. A breakdown by a category is asked "
            'here with \'by <category>\' wording ("ODA by sector", "debt by instrument"), '
            "or by naming the role in `open_roles` for a side of a flow"
        ),
    )
    entities: list[SearchEntity] | None = Field(
        default=None,
        max_length=_MAX_PART_ENTITIES,
        description="who or where, with the relational phrase as spoken",
    )
    time: str | None = Field(
        default=None,
        min_length=1,
        max_length=_MAX_TIME_CHARS,
        description=(
            "the time phrase, in one of these forms only: "
            + ", ".join(f"'{form}'" for form in TIME_FORMS)
            + ". A future or target year goes here as 'YYYY', and search says when "
            "the data does not reach it"
        ),
    )
    unit: str | None = Field(
        default=None,
        min_length=1,
        max_length=_MAX_UNIT_CHARS,
        description=(
            "the unit or price basis the user stated, in their words "
            "(\"in constant 2015 dollars\" is 'constant 2015 US dollars'); leave it out when "
            "the user stated none, and search elects one and names the others it holds. "
            "Whether a flow is counted as commitments, gross or net disbursements goes in "
            "`variable`, and only when the user named it."
        ),
    )
    open_roles: list[Annotated[str, Field(min_length=1, max_length=_MAX_ROLE_CHARS)]] | None = (
        Field(
            default=None,
            min_length=1,
            max_length=2,
            description=(
                "a flow side the ask lists member by member, as a role word, e.g. ['creditor'] "
                "for 'which creditors' or 'by creditor'; use only for an origin or destination "
                "side of a flow, never a side one of the entities names. A total across a side "
                "sends none and names the population the user asked for as an entity: "
                "on official-finance measures (DAC2a, CRS flows 10 and 60) 'all donors' and a "
                "donor side left unnamed read the official donors only, which search says, and "
                "'official donors' is the whole donor side. A private donor named on ODA gets no "
                "data. On other measures 'all donors' covers official and private donors, and "
                "where they list private donors search refuses 'official donors' "
                "(`entity_role_not_admitted`): open the donor side and keep the rows whose "
                "`financingProvider_party_kind` is `party` and `financingProvider_party_class` "
                "is `official`. For a named population, "
                "search binds the source's published total. Where the source publishes none, "
                "search says so and returns the members, whose sum is "
                "the total"
            ),
        )
    )
    sources: list[SearchSource] | None = Field(
        default=None,
        min_length=1,
        max_length=_MAX_PART_SOURCES,
        description=(
            "the publishers or datasets the user names for this part, in their own "
            "words, each with `exclude` when the user asks to leave it out; a lender, "
            "donor or recipient the flow runs from or to is an entity, not a source"
        ),
    )
    source_code: str | None = Field(
        default=None,
        min_length=1,
        max_length=_MAX_SOURCE_CODE_CHARS,
        description=(
            "a publisher's own indicator code, exactly as the user or a skill wrote it, "
            "e.g. 'DT.TDS.DEGG.CD'. It names a family of variables, so keep the rest of "
            "the ask (places, time, `open_roles`) in the other fields. `variable` holds "
            "the user's words for the measure, or the code itself when the user gives none"
        ),
    )
    separate: bool | None = Field(
        default=None,
        description=(
            "true on each part of a comparison sent as several parts, such as 'health aid' "
            "and 'education aid' for 'health versus education aid', so search answers each "
            "part on its own; leave unset otherwise, since search may merge parts that "
            "differ only in one category or place into one answer"
        ),
    )


class SearchContext(BaseModel):
    """The conversation a search is made in, sent by the harness in the request's
    `_meta` under `SEARCH_CONTEXT_META_KEY`.

    `user_message` is the user's own words for the turn, amendments and
    answers included, from which Search reads intent and explicit scope.
    `carried_entries` are the scope entries the conversation settled on
    earlier parts, oldest first, each with provenance `carried`, in Search's
    `Entry` shape (`data_mcp.search.scope.ScopeEntry`). Search attaches each to a
    part by axis and concept.
    """

    model_config = ConfigDict(extra="forbid")

    user_message: str | None = Field(default=None, min_length=1)
    carried_entries: list[ScopeEntry] = Field(default_factory=list)


async def search(
    parts: Annotated[
        list[SearchPart],
        Field(min_length=1, max_length=MAX_PARTS, description=SEARCH_PARTS_RULE),
    ],
) -> ToolResult:
    """Find what data and indicators exist for the user's ask.

    Call this first for a question about development-finance data: it resolves
    their ask into concrete dataset definitions, each identified by a spec_id
    that later data retrieval uses as its handle. Split a compound ask into one
    part per measured variable ("aid to Kenya, and malaria deaths there" is two parts):

    ```json
    {"parts": [
      {"variable": "aid", "entities": [{"text": "Kenya", "role": "to"}]},
      {"variable": "malaria deaths", "entities": [{"text": "Kenya"}]}
    ]}
    ```

    A breakdown by a category is asked in `variable` with "by <category>"
    wording: "top sectors of US aid" is `{"variable": "ODA by sector",
    "entities": [{"text": "United States", "role": "from"}]}`. A future or
    target year goes in `time` as `YYYY`, so search answers that the year is
    unavailable when it is.

    Fill `variable` and each entity's `text` with the user's own words. Do not
    translate, normalise, or guess canonical names, and include only the
    fields the user actually expressed. An entity that names a set of places
    keeps the set's name as `text`, with `members: true` when the ask is for
    each member on its own: "African countries" is `{"text": "Africa",
    "members": true}`, and "Africa" alone is the region as one place. `role` and
    `time` are matched against a fixed grammar, not free text: `role` names
    which side of the flow the entity is on -- a word for where it originates
    (e.g. donor, provider, creditor, exporter) is "from", a word for where it
    is directed (e.g. recipient, debtor, importer) is "to"; `time` takes only
    the forms its own description lists. `open_roles` lists each member of
    a flow side, in the same role words: send it for a "by creditor" or
    "which creditors" ask. A total across a side sends no `open_roles` and
    names the population the user asked for. "Total aid to Ethiopia from all
    donors" is `{"variable": "aid", "entities": [{"text": "Ethiopia", "role":
    "recipient"}, {"text": "all donors", "role": "donor"}]}`. On
    official-finance measures (DAC2a, CRS flows 10 and 60), "all donors" and a
    donor side left unnamed read the official donors only, which search says,
    and "official donors" is the whole donor side. A private donor named on
    ODA gets no data. On other measures "all donors" covers official and
    private donors, and where they list private donors search refuses
    "official donors" (`entity_role_not_admitted`): open the donor side, read
    it with get_data, and keep the rows whose `financingProvider_party_kind`
    is `party` and `financingProvider_party_class` is `official`. For a named
    population, search binds the source's published total. Where the source
    publishes none, search says so and returns the members, whose sum is the
    total. A party whose members several reporting organisations file comes
    back as those members; sum them from `get_data`.
    "Who are Kenya's top 5 creditors?" is `{"variable": "external debt",
    "entities": [{"text": "Kenya", "role": "debtor"}], "open_roles":
    ["creditor"]}`. A flow role may contain countries and organisations, so
    opening it does not restrict the entity type. A ranking among a set's
    members keeps the set: "top 5 African countries" keeps `{"text":
    "Africa", "members": true}`, and a country the user names stays an
    entity. Do not add "World" as
    a stand-in for an open population; retain it when the user asks for the
    World total.
    A `role_text_not_recognised` or `time_text_not_parsed` warning in the
    response means that field needs rephrasing into that grammar. A
    publisher or dataset the user names, to read from or to leave out, goes
    in the part's `sources` as spoken: "Ghana's debt service from IDS" is
    `{"text": "IDS"}`, and "aid to Kenya, not from CRS" is `{"text": "CRS",
    "exclude": true}`. A lender or recipient the flow runs to or from stays
    an entity with its role: "debt service to the World Bank" names the
    World Bank as an entity. When a source is ambiguous, ask the user which
    candidate they mean, then retry with that candidate's `ref` on the same
    source entry, keeping its `text` and `exclude` flag. A publisher's
    indicator code that the user or a skill gives ("DT.TDS.DEGG.CD") goes in
    the part's `source_code`, and `variable` holds the user's words for the
    measure, or the code itself when the user gives none. When Search reports
    the code ambiguous (`source_code_ambiguous`), retry with a `sources` entry
    naming one of the sources it lists.

    Two entities written alike stay two rows when each carries its `name` or
    `dcid`: "aid from Congo to Congo" sends `{"text": "Congo", "role": "from",
    "name": "Democratic Republic of the Congo"}` and `{"text": "Congo", "role":
    "to", "name": "Republic of the Congo"}`. A row takes `name` or `dcid`,
    never both. When an entity's words could mean several places or parties,
    search answers with a candidates part that holds one dataset per meaning,
    each sentence naming the place or party it reads: choose by spec_id, and
    ask the user when the choice is theirs. Where it refuses the entity
    instead, the digest lists the entity with its candidates' dcids: ask the
    user which one is meant, then resend that row with the candidate's
    `dcid`, keeping its `text` and `role`.

    Returns:
        Search's reading of the question. For a question that names data, a
        digest with one block per part, each keyed by that part's own
        status: `definite` (a resolved spec_id), `candidates` (several
        plausible readings, choose one by spec_id), `no_data` (no
        series to give: its block says whether there is no data, the ask was
        not understood, a source could not be read, or the figures are
        withheld, and may suggest nearby alternatives), or `unsupported` (out of
        scope, with the reason). Beneath the blocks, one line naming the
        methodology guides for these results by id; `get_skill` returns a guide
        by id. Structured content repeats each part's status and spec_ids, and
        the guide ids, for hosts that read it. A definite part's coverage line names the years served
        ("data for 2000 to 2023") when the call sent no `time` for that part
        or the data differs from the years sent, and names none when the data
        covers the years sent. A `time` open at one end, such as "since
        2010", counts as sent.
    """
    context = _search_context()
    if isinstance(context, ToolResult):
        return context
    try:
        body = answer_route.to_answer_request(parts, context=context)
    except answer_route.UnstatableArgumentError as exc:
        return to_tool_result(
            ToolRefusal.request_invalid(tool="search", pointer=exc.pointer, detail=str(exc))
        )
    answer = await answer_route.ask_answer(body, budget_s=SEARCH_CALL_BUDGET_S)
    if isinstance(answer, ToolResult):
        return answer
    descriptions = await answer_route.skill_descriptions(answer)
    try:
        return answer_route.answer_result(answer, descriptions=descriptions, parts=parts)
    except (AttributeError, KeyError, TypeError) as exc:
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail=shape_mismatch_detail("search answer", exc)
            )
        )


def search_description() -> str:
    """The `search` tool's listed description: its whole docstring, the `Returns` section
    included, since that section states how an ambiguous name is answered and which
    years a coverage line names."""
    return inspect.getdoc(search) or ""


def render_answer_digest(
    answer: Mapping[str, Any],
    *,
    years_asked: Sequence[bool] | None,
    sources_pointer: str,
) -> str:
    """The digest of a `/v2` answer, as `search` writes it: `answer` read into entries
    (`data_mcp.search.digest_v2.collect_v2`) and rendered with `sources_pointer`. A
    parent that serves the digest again from the answer in `_meta` calls this."""
    entries = collect_v2(answer, years_asked=years_asked)
    return render(entries, sources_pointer=sources_pointer)


def _request_context() -> object | None:
    """The context the current call's `_meta` carries (`common.telemetry.mcp_middleware.call_meta`,
    an in-process call's included), unread; `None` when it carries
    none or no call is in flight."""
    meta = call_meta()
    return meta.get(SEARCH_CONTEXT_META_KEY) if meta else None


def _search_context() -> SearchContext | ToolResult | None:
    """The conversation context the current call sends (`_request_context`), read as a
    `SearchContext`; `None` when it sends none or `Settings.search_sends_conversation_context`
    is off, which logs the drop and marks the span; or the refusal of a context that is
    not a `SearchContext`."""
    sent = _request_context()
    if sent is not None and not settings().search_sends_conversation_context:
        logger.debug("search context dropped: search_sends_conversation_context is off")
        trace.get_current_span().set_attribute("dfo.search.context_dropped", True)
        sent = None
    try:
        return None if sent is None else SearchContext.model_validate(sent)
    except ValidationError as exc:
        return to_tool_result(
            ToolRefusal.request_invalid(
                tool="search",
                pointer=f"/_meta/{SEARCH_CONTEXT_META_KEY}",
                detail=f"the search context is not a SearchContext: {exc}",
            )
        )
