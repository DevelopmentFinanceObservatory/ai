"""The `search` tool: data-mcp's wrapper over the Search API's parsed door.

A conjunction arrives already split into `parts`, one per variable asked
for. The door's field names are close to the tool's without matching them
(`variable`/`time`/`unit`/`role` versus the wire's
`variable_text`/`time_text`/`unit_text`/`role_text`, and a source's `exclude`
flag versus the wire's `polarity`), so `to_wire_request` translates. A success
result puts the digest in `content`, a small model-facing answer in
`structuredContent`, and the upstream envelope in `_meta` (see
`data_mcp.search.result`). A caller in a conversation sends a `SearchContext`
in the request's `_meta`, which a parsed request, and a `/v2` answer request as its
`context`, carries to Search when `Settings.search_sends_conversation_context` is on.
Rendering the digest and the answer lives in `data_mcp.search.digest`; the shared
upstream client lives in `data_mcp.upstream.holder`. With `Settings.search_reads_v2_answer` on, the parts go
to dfo-apis' `/v2` answer route instead (`data_mcp.search.answer_route`), and the
result carries the `/v2` answer in `_meta` under `SEARCH_ANSWER_META_KEY` in place of
the envelope. `search_v1` takes the resolve route under either setting.
"""

from __future__ import annotations

import inspect
import logging
import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Self

from common.mcp.meta_keys import SEARCH_CONTEXT_META_KEY, SEARCH_ENVELOPE_META_KEY
from common.mcp.refusal import shape_mismatch_detail, unparsed_detail
from common.service.call_limit import CallDeadline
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

from data_mcp.definitions.identity import IdentityMismatch
from data_mcp.definitions.protocol import StoredDefinition
from data_mcp.definitions.writes import put_definitions, stored_definition
from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error, to_tool_result
from data_mcp.search import answer_route
from data_mcp.search.answer import render_answer, withheld_warning_codes
from data_mcp.search.digest import render, render_digest
from data_mcp.search.digest_v2 import collect_v2
from data_mcp.search.scope import MAX_CARRIED_ENTRIES, MAX_USER_MESSAGE_CHARS, ScopeEntry
from data_mcp.settings import settings
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.holder import get_client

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


def to_wire_request(
    parts: Sequence[SearchPart],
    *,
    context: SearchContext | None = None,
) -> dict[str, Any]:
    """Translate tool-facing parts into the parsed door's wire request body.

    The body carries `context`'s user message and carried entries as
    the input's `user_message` and `carried_entries`, each when set, within
    the door's limits: the message's last 4,000 characters, since a turn's
    amendments and answers are appended to it, and the 16 newest entries,
    the list being oldest first.
    """
    input_block: dict[str, Any] = {
        "kind": "parsed",
        "parts": [_wire_part(part) for part in parts],
    }
    if context is not None and context.user_message is not None:
        input_block["user_message"] = context.user_message[-MAX_USER_MESSAGE_CHARS:]
    if context is not None and context.carried_entries:
        input_block["carried_entries"] = [
            entry.model_dump(mode="json", exclude_none=True)
            for entry in context.carried_entries[-MAX_CARRIED_ENTRIES:]
        ]
    return {
        "schema_version": 1,
        "input": input_block,
        # `include_observations` is left unset because its default is already off.
        # `facet_options` arrives on every definite spec without a flag.
        # `include_skills` names the skills each result calls for, which the
        # digest lists for `get_skill`.
        "response_options": {"include_skills": True},
    }


def _wire_part(part: SearchPart) -> dict[str, Any]:
    wire: dict[str, Any] = {"variable_text": part.variable}
    if part.entities is not None:
        wire["entities"] = [_wire_entity(entity) for entity in part.entities]
    if part.time is not None:
        wire["time_text"] = part.time
    if part.unit is not None:
        wire["unit_text"] = part.unit
    if part.open_roles is not None:
        wire["open_roles"] = part.open_roles
    if part.sources is not None:
        wire["sources"] = [
            {
                "text": source.text,
                "polarity": "exclude" if source.exclude else "include",
                **({"ref": source.ref} if source.ref is not None else {}),
            }
            for source in part.sources
        ]
    if part.source_code is not None:
        wire["source_code"] = part.source_code
    if part.separate:
        wire["separate"] = True
    return wire


def _wire_entity(entity: SearchEntity) -> dict[str, Any]:
    wire: dict[str, Any] = {"text": entity.text}
    if entity.role is not None:
        wire["role_text"] = entity.role
    if entity.members:
        wire["members"] = True
    if entity.name is not None:
        wire["name"] = entity.name
    if entity.dcid is not None:
        wire["dcid"] = entity.dcid
    return wire


def _spec_nodes(envelope: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Every Spec-shaped node across `envelope["parts"]` that might carry a definition to register.

    Each part is discriminated on its own `status`, so at most one of these
    locations is ever populated per part: `spec` (definite), `candidates.specs`
    (candidates), or `no_data.nearest_real` and `no_data.flagged_match`
    (no_data). `flagged_match` is a single `FlaggedMatchSpec | None`, never a
    list. `unsupported`'s own node omits `spec_id` by construction, so it is
    never walked here.
    """
    nodes: list[Mapping[str, Any]] = []
    for part in envelope.get("parts") or []:
        status = part.get("status")
        if status == "definite":
            spec = part.get("spec")
            if spec is not None:
                nodes.append(spec)
        elif status == "candidates":
            candidates = part.get("candidates") or {}
            nodes.extend(candidates.get("specs") or [])
        elif status == "no_data":
            no_data = part.get("no_data") or {}
            nodes.extend(no_data.get("nearest_real") or [])
            flagged_match = no_data.get("flagged_match")
            if flagged_match is not None:
                nodes.append(flagged_match)
    return nodes


def _verified_siblings(node: Mapping[str, Any]) -> list[StoredDefinition]:
    """The definitions of `node`'s sibling measures that hash to their spec_id.

    A sibling whose identity does not hash is logged with both spec_ids and
    removed from `resolved.alternative_measures`, so the digest never offers
    an id `get_data` cannot resolve. A mismatch in the elected spec refuses
    the call (`_register_definitions`). A `resolved` that is not an object
    offers no siblings, and the spec's own reader refuses it downstream.
    """
    resolved = node.get("resolved")
    if not isinstance(resolved, dict):
        return []
    alternatives = resolved.get("alternative_measures") or []
    kept: list[Mapping[str, Any]] = []
    definitions: list[StoredDefinition] = []
    for alternative in alternatives:
        try:
            stored = stored_definition(alternative)
        except IdentityMismatch:
            logger.warning(
                "skipped sibling measure %s of %s: its identity does not hash to its spec_id",
                alternative["definition"]["spec_id"],
                node.get("spec_id"),
            )
            continue
        kept.append(alternative)
        if stored is not None:
            definitions.append(stored)
    if len(kept) != len(alternatives):
        resolved["alternative_measures"] = kept
    return definitions


async def _register_definitions(envelope: Mapping[str, Any]) -> ToolResult | None:
    """Write every spec_id-carrying definition in `envelope` to the definition store.

    A node with no `definition`, or a `definition` with no `spec_id`, is
    skipped silently. Each spec's `resolved.alternative_measures` entries are
    written too (`_verified_siblings`). A spec's `resolved.scope_choices`
    writes nothing: its compiled identity is the spec's own, its base is the
    identity a switch posts back to Search, and its options carry no
    spec_id. An option is registered only once Search compiles it, which it
    does for an available option alone. Returns a refusal `ToolResult` in
    place of the search's own result when a spec's definition identity doesn't
    reproduce its own spec_id, or when the store itself can't be written to;
    returns `None` otherwise, including when there was nothing to write. Awaited before
    `search` returns, so an id the digest names is always registered by the
    time the call completes. A fast model racing its own ids cannot beat it.
    """
    definitions: list[StoredDefinition] = []
    for node in _spec_nodes(envelope):
        try:
            stored = stored_definition(node)
        except IdentityMismatch as exc:
            return to_tool_result(ToolRefusal.capability_unavailable(detail=str(exc)))
        if stored is not None:
            definitions.append(stored)
        definitions.extend(_verified_siblings(node))
    return await put_definitions(definitions)


def _request_context() -> object | None:
    """The context the current call's `_meta` carries (`common.telemetry.mcp_middleware.call_meta`,
    an in-process call's included), unread; `None` when it carries
    none or no call is in flight."""
    meta = call_meta()
    return meta.get(SEARCH_CONTEXT_META_KEY) if meta else None


def _unusable_envelope(exc: Exception) -> ToolResult:
    return to_tool_result(
        ToolRefusal.upstream_response_unusable(
            detail=shape_mismatch_detail("search response envelope", exc)
        )
    )


def _call_deadline(budget_s: float) -> CallDeadline:
    """The deadline for one resolve call: a retry starts only while time remains on it."""
    return CallDeadline.after(budget_s)


async def resolve_and_register(
    wire: Mapping[str, Any],
    *,
    tool: str = "search",
    budget_s: float = SEARCH_CALL_BUDGET_S,
    read_timeout_s: float | None = None,
) -> dict[str, Any] | ToolResult:
    """POST `wire` to the Search API's resolve route and register every definition its envelope carries.

    `tool` is the calling tool, which an upstream refusal names.
    `budget_s` bounds the call, retries included (`_call_deadline`).
    `read_timeout_s` overrides the client's read timeout
    for each attempt (`Settings.upstream_read_timeout_s` when `None`).

    Returns the envelope, or the refusal `ToolResult` a caller returns in its
    place: the upstream refused or could not be reached, the body is not a
    resolution envelope, or a definition was not stored (`_register_definitions`).
    A body with no `kind`, or a null one, is a resolution, and every other `kind`,
    a falsy one included, is refused. Other kinds come from Search's raw-text door,
    which this service does not call, so one here breaks the resolve contract. A
    resolution carries at least one part, so one with none is refused too. The
    refusal's log line names the kind or the empty parts and the upstream trace id.
    """
    client = get_client()
    try:
        response = await client.request(
            "POST",
            "/api/search/resolve",
            route="/api/search/resolve",
            json=wire,
            timeout=read_timeout_s,
            deadline=_call_deadline(budget_s),
        )
    except UpstreamError as exc:
        return to_tool_result(from_upstream_error(exc, tool=tool))
    try:
        envelope = response.json()
    except ValueError as exc:
        # A non-JSON body would otherwise raise straight out of the tool;
        # fastmcp's own dispatch loop re-raises an unguarded exception here
        # unwrapped rather than folding it into a `ToolError`, bypassing this
        # refusal grammar entirely, the same class of gap `get_data/tool.py`
        # already guards its own mint response against. `httpx2.Response.json()`
        # raises `json.JSONDecodeError` for malformed JSON and the unrelated
        # `UnicodeDecodeError` for a body that isn't valid UTF-8. The two are
        # siblings, both `ValueError` subclasses, neither a subclass of the
        # other, so catching the shared ancestor is what catches both.
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail=unparsed_detail("search response body", exc)
            )
        )
    try:
        # `_register_definitions` walks the envelope with `.get()` and no type
        # check on what it finds, so a body that parsed as JSON but isn't an
        # envelope raises one of these rather than a `ToolError`. The
        # refusals it returns are values, not exceptions, and pass through
        # untouched.
        kind = envelope.get("kind")
        if kind is None:
            kind = "resolution"
        if kind != "resolution" or not envelope.get("parts"):
            diagnostics = envelope.get("diagnostics")
            trace_id = diagnostics.get("trace_id") if isinstance(diagnostics, dict) else None
            problem = (
                f"a {kind!r} answer is not a resolution"
                if kind != "resolution"
                else "a resolution has no parts"
            )
            return _unusable_envelope(ValueError(f"{problem} (upstream trace {trace_id})"))
        refusal = await _register_definitions(envelope)
    except (AttributeError, KeyError, TypeError) as exc:
        return _unusable_envelope(exc)
    if refusal is not None:
        return refusal
    return envelope


async def search(
    parts: Annotated[list[SearchPart], Field(min_length=1, max_length=MAX_PARTS)],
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
    the digest lists each such entity with its candidates' dcids: ask the user
    which one is meant, then resend that row with the candidate's `dcid`,
    keeping its `text` and `role`.

    A comparison of two categories of one measure ("health versus education
    aid") is one part per category, each with `separate: true`, and so is
    any other comparison sent as several parts. Search may otherwise merge
    parts that differ in one category or place into one answer. A total
    over several categories ("health and education aid") stays one part.

    Args:
        parts: One entry per variable asked about, 1..6.

    Returns:
        Search's reading of the question. For a question that names data, a
        digest with one block per part, each keyed by that part's own
        status: `definite` (a resolved spec_id), `candidates` (several
        plausible readings, choose one by spec_id), `no_data` (nothing
        available; may suggest nearby alternatives), or `unsupported` (out of
        scope, with the reason). Beneath the blocks, the skills that apply
        to these results, each by id with its description; pass an id to
        `get_skill` to load that skill's guidance. Structured content repeats
        each part's status and spec_ids, and the skill ids, for hosts that
        read it.
    """
    if settings().search_reads_v2_answer:
        return await _search_v2(parts)
    return await search_v1(parts)


_V1_AMBIGUOUS_ENTITY = (
    "When an entity's words could mean several places or parties, the digest lists each "
    "such entity with its candidates' dcids: ask the user which one is meant, then "
    "resend that row with the candidate's `dcid`, keeping its `text` and `role`."
)
_V2_AMBIGUOUS_ENTITY = (
    "When an entity's words could mean several places or parties, search answers with "
    "a candidates part that holds one dataset per meaning, each sentence naming the "
    "place or party it reads: choose by spec_id, and ask the user when the choice is "
    "theirs. Where it refuses the entity instead, the digest lists the entity with its "
    "candidates' dcids: ask the user which one is meant, then resend that row with the "
    "candidate's `dcid`, keeping its `text` and `role`."
)
_V1_STRUCTURED_CONTENT = (
    "Structured content repeats each part's status and spec_ids, and the skill ids, "
    "for hosts that read it."
)
_V2_STRUCTURED_CONTENT = (
    _V1_STRUCTURED_CONTENT
    + " A definite part's coverage line names the years served (\"data for 2000 to "
    '2023") when the call sent no `time` for that part or the data differs from the '
    "years sent, and names none when the data covers the years sent. A `time` open at "
    'one end, such as "since 2010", counts as sent.'
)


def _swap(doc: str, old: str, new: str) -> str:
    """`doc` with the sentence `old`, however its lines wrap, replaced by `new`."""
    pattern = re.compile(r"\s+".join(re.escape(word) for word in old.split()))
    if len(pattern.findall(doc)) != 1:
        raise ValueError(f"the search docstring does not hold exactly one: {old[:40]!r}")
    return pattern.sub(lambda _: new, doc)


def search_description() -> str | None:
    """The `search` tool's listed description for the current settings: `None` (the
    docstring) with `Settings.search_reads_v2_answer` off, and with it on the docstring
    worded for the `/v2` answer, which answers an ambiguous name with a candidates part
    and states the rule for the served years."""
    if not settings().search_reads_v2_answer or search.__doc__ is None:
        return None
    doc = inspect.cleandoc(search.__doc__)
    doc = _swap(doc, _V1_AMBIGUOUS_ENTITY, _V2_AMBIGUOUS_ENTITY)
    return _swap(doc, _V1_STRUCTURED_CONTENT, _V2_STRUCTURED_CONTENT)


def render_answer_digest(
    answer: Mapping[str, Any],
    *,
    skill_descriptions: Mapping[str, str] | None,
    years_asked: Sequence[bool] | None,
    sources_pointer: str,
) -> str:
    """The digest of a `/v2` answer, as `search` writes it: `answer` read into entries
    (`data_mcp.search.digest_v2.collect_v2`) and rendered with `sources_pointer`. A
    parent that serves the digest again from the answer in `_meta` calls this."""
    entries = collect_v2(answer, skill_descriptions=skill_descriptions, years_asked=years_asked)
    return render(entries, sources_pointer=sources_pointer)


async def search_v1(
    parts: Annotated[list[SearchPart], Field(min_length=1, max_length=MAX_PARTS)],
) -> ToolResult:
    """`search` through the Search API's resolve route, whatever
    `Settings.search_reads_v2_answer` says: the result carries the envelope in `_meta`
    under `SEARCH_ENVELOPE_META_KEY`. The harness's own in-process calls of `search` run
    this with `Settings.search_reads_v2_answer` off (`data_mcp.server.harness_search`)."""
    context = _search_context()
    if isinstance(context, ToolResult):
        return context
    wire = to_wire_request(parts, context=context)
    envelope = await resolve_and_register(wire)
    if isinstance(envelope, ToolResult):
        return envelope
    try:
        content = render_digest(envelope)
        answer = render_answer(envelope)
    except (AttributeError, KeyError, TypeError) as exc:
        return _unusable_envelope(exc)
    if withheld := withheld_warning_codes(envelope):
        logger.info("search: warnings withheld from the model: %s", ", ".join(withheld))
    return ToolResult(
        content=content,
        structured_content=answer,
        meta={SEARCH_ENVELOPE_META_KEY: envelope},
        is_error=False,
    )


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


async def _search_v2(parts: Sequence[SearchPart]) -> ToolResult:
    """`search` through dfo-apis' `/v2` answer route (`data_mcp.search.answer_route`),
    with the conversation context the call sends (`_search_context`)."""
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
