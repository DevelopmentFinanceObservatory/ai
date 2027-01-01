"""The `get_data` tool: retrieves the data behind a question, or a spec_id a prior `search`
minted.

`search` resolves an ask into a spec_id but never fetches the underlying data. A `question`
does both in one call where it has one reading (`data_mcp.get_data.question`).
`get_data` reads the latest version of the dataset through dfo-apis' `/v2` routes and returns
a frame reference plus a digest. A call for the dataset as stored reads it as it stands
(`data_mcp.get_data.version_path`). A call that sets a `scope`, a sum or a `breakdown` first
stores the dataset it asks for, an edit of the base or a calculation over it, and reads that
one (`data_mcp.get_data.asked`). A background call from the harness
(`data_mcp.get_data.admission`) asks dfo-apis to build the latest version and answers at once
(`version_path.request_in_background`).
"""

from __future__ import annotations

import time
from typing import Annotated

from common.moves.rules import GOAL_DESCRIPTION
from common.service.call_limit import CallDeadline, Clock
from common.service.caller import current_writer
from fastmcp import Context
from fastmcp.tools import ToolResult
from opentelemetry import trace
from pydantic import Field

from data_mcp.get_data import question as asked_question
from data_mcp.get_data import version_path
from data_mcp.get_data.admission import (
    BACKGROUND_ADMISSION,
    BACKGROUND_LOAD,
    BACKGROUND_MINT_SPAN_ATTRIBUTE,
    Admission,
    requested_admission,
)
from data_mcp.get_data.asked import changes_dataset, read_asked
from data_mcp.get_data.models import Breakdown, GetDataScope, StatVarsReading
from data_mcp.refusals.refusal import ToolRefusal, to_tool_result
from data_mcp.settings import settings
from data_mcp.upstream.deadline import current_call_budget
from data_mcp.upstream.holder import get_client

# `data_mcp.definitions.identity.spec_id_for` mints "spec_" + 32
# lowercase hex chars.
SPEC_ID_PATTERN = r"^spec_[0-9a-f]{32}$"

# The clock a call's deadline reads. Tests replace it to move time without sleeping.
_deadline_clock: Clock = time.monotonic

# The combined server sends each call with `place_types` set and lists the tool without
# it (`server.PUBLIC_SHAPES`), so every public `get_data` frame carries these columns.
TYPE_COLUMNS = (
    "A frame carries observationAbout_type on places, or financingProvider_party_kind and "
    "financingRecipient_party_kind (party, residual or total) on a flow."
)

STORES = (
    "A sum, breakdown or scope can store a shared derived dataset, and a build counts towards "
    "the daily allowance."
)


async def get_data(
    spec_id: Annotated[
        str | None,
        Field(
            default=None,
            pattern=SPEC_ID_PATTERN,
            description="The spec_id from a prior `search` digest, or from this tool's own frame reference.",
        ),
    ] = None,
    question: Annotated[
        str | None,
        Field(
            default=None,
            min_length=1,
            max_length=asked_question.MAX_QUESTION_CHARS,
            description=(
                "A data question for one measure, in the user's words, in place of a spec_id: "
                '"ODA from Germany to Kenya since 2015". Name the measure, the places and the '
                "years. A question with several readings returns them to choose from, and no data."
            ),
        ),
    ] = None,
    scope: Annotated[
        GetDataScope | None,
        Field(
            default=None,
            description="Changes who and when before reading; see the tool description.",
        ),
    ] = None,
    stat_vars: Annotated[
        StatVarsReading,
        Field(
            description=(
                "How to return a spec that covers several StatVars, such as aid to several "
                'sectors. "separate" returns one series per StatVar. "sum" adds them up for '
                "each year, provider, recipient or place, so a yearly total across "
                'all recipients still needs an aggregate by period. Use "sum" when the '
                'question asks for the total and "separate" when it compares or breaks down '
                "the StatVars. A spec with one StatVar returns the same data either way. "
                "StatVars that cannot be added up safely (gross and net amounts together, "
                "for example) refuse with rollup_not_summable; do not retry it."
            )
        ),
    ] = "separate",
    place_types: Annotated[
        bool,
        Field(
            description=(
                "Add the Data Commons types of each place the frame names as an "
                'observationAbout_type column. Values are comma-joined ("Country", '
                '"AdministrativeArea1,State", "Place" for Earth), and "untyped" for a place '
                "with none. On a flow frame it adds each party side's type and three cells "
                "named for the side instead: financingProvider_type, financingRecipient_type, "
                "financingProvider_party_kind, financingRecipient_party_kind and so on. "
                "party_kind is party, residual, or total for a group total such as "
                '"Africa, Total", which sums and ranks leave out; party_class is official, '
                'private or residual; party_whole is "true" on the published total of a whole population '
                'such as "Official Donors, Total", and "false" elsewhere. Whole totals add up '
                "with each other when they are the only rows. Beside members of a class a whole "
                "total does not hold, it stays: summed with them on a side a sum pools, and as "
                "its own row on a side an operation groups by. A whole total that may hold a "
                "member is left out of a grouped side and refuses on a pooled one. A side an "
                'operation ranks leaves every total out beside its members. A cell reads "untyped" '
                "where the party has no value. Set it for a spec that "
                "names no place: its frame holds every place with data, at every level, so a filter "
                "(a place_level predicate on observationAbout_type, such as Country) can keep one "
                "level before a rank or a total."
            )
        ),
    ] = False,
    breakdown: Annotated[
        Breakdown | None,
        Field(
            default=None,
            description=(
                "Break the total down by one hierarchical code system, rolled up to one "
                'level, e.g. {"code_system": "crsPurpose", "level": 0} for aid by sector '
                "group. Every StatVar is added into its code's ancestor at that level, for "
                "each year, provider, recipient or place, and the frame's "
                "stat_var_<code_system> column names that ancestor. The spec lists codes of "
                "that system, as one does whose search named several sectors, or names none and "
                "holds them all. One that lists a single code takes a level below that code. "
                'Use it with stat_vars "separate"; "sum" refuses beside it.'
            ),
        ),
    ] = None,
    # Read by the combined server, which orders the digest's `Next:` line for it
    # (`harness.public_mcp.server.next_line`).
    goal: Annotated[str | None, Field(default=None, description=GOAL_DESCRIPTION)] = None,
    *,
    ctx: Context,
) -> ToolResult:
    """Retrieve the data behind a question, or behind a spec_id a prior `search` call minted.

    Send exactly one of the two. A `question` about one measure is searched and read in
    this one call, and the result ends with how DFO read it, which you check against what
    the user asked. When the question has several readings, several measures or no data,
    the result is what `search` returns and no data is read: choose a reading, then call
    this tool with its spec_id. Use `search` for a comparison of several measures.

    With a spec_id from `search`, it reads that dataset. Either way it returns
    a frame reference -- `{spec_id, content_version}` -- that identifies this exact
    retrieval for downstream tools to use. A `scope`, a "sum" or a `breakdown` reads
    another dataset made from this one, so the returned spec_id then differs from the
    one you passed in; the returned id names the data served. A sum, breakdown or scope
    can store a shared derived dataset, and a build counts towards the daily allowance.

    `scope` narrows or widens WHO and WHEN, never WHAT is measured -- a change to the
    variable itself belongs to `search`. Each top-level member you supply (`entities`,
    `window`, `facets`) REPLACES that whole member; anything you omit stays as it was.
    So an addition must restate what it keeps: to add Ghana to a spec whose recipients
    are Togo, with France as provider, send
    `entities: {"provider": ["France"], "recipient": ["Togo", "Ghana"]}`. Sending
    `{"recipient": ["Togo", "Ghana"]}` alone drops France and returns every provider to
    Togo and Ghana. An empty map, `entities: {}`, is a deliberate clear: it covers
    every place.

    Entities are supplied as names, exactly as spoken ("France", "Sub-Saharan Africa").
    A dcid skips resolution: a value marked `dcid:` (e.g. "dcid:GroupOfSeven", as an
    `entity_ambiguous` refusal's candidates carry it) or an unmarked `namespace/id`
    (e.g. "country/GEO"). Copy a dcid from a refusal or another tool's output; never
    invent one. A group or region such as the G7 scopes its member countries. "World"
    resolves to the world as one place.

    A spec that names no place covers every place with data, at every
    level: the world, regions, World Bank groups, countries and their
    subdivisions.

    Args:
        spec_id: The spec_id from a prior `search` digest, or from this
            tool's own frame reference on a previous call.
        question: The user's data question, in place of a spec_id.
        scope: Who and when to change, replacing whole members (`entities`,
            `window`, `facets`) as described above. Omit it to read the dataset as
            stored.
        stat_vars: "separate" (the default) for one series per StatVar; "sum" for
            their total.
        place_types: Whether to add the places' types (`observationAbout_type`), or
            each party's type and its kind, class and whole cells on a flow frame, for a
            spec that names no place.
        breakdown: The code system and hierarchy level to add the StatVars up within.
        goal: What the user wants to find out.

    Returns:
        A digest: an acknowledgement of what was retrieved, its coverage,
        the frame reference `{spec_id, content_version}` for downstream
        tools, then the citation and any notes. On `/mcp` the
        public server appends a `Next:` line of the calls the frame admits.
    """
    config = settings()
    admission = requested_admission()
    if admission is not None:
        # Marks a retrieval code started early. An early load's is marked whether or not
        # the model went on to use it, so a count of the retrievals a model asked for reads
        # the harness's unmarked `dfo.tool_result` observations.
        trace.get_current_span().set_attribute(BACKGROUND_MINT_SPAN_ATTRIBUTE, True)
    budget_deadline_s = current_call_budget().deadline_s
    deadline_s = config.get_data_deadline_s if budget_deadline_s is None else budget_deadline_s
    deadline = CallDeadline.after(deadline_s, clock=_deadline_clock)
    if breakdown is not None and stat_vars == "sum":
        return to_tool_result(
            ToolRefusal.request_invalid(
                tool="get_data",
                pointer="/stat_vars",
                detail='"sum" totals the whole family into one series, which leaves no '
                'code to break it down by; use "separate" with breakdown',
            )
        )
    if (spec_id is None) == (question is None):
        return to_tool_result(
            ToolRefusal.request_invalid(
                tool="get_data",
                pointer="/spec_id" if question is None else "/question",
                detail="send exactly one of spec_id and question",
            )
        )
    answer = None
    if question is not None:
        answer = await asked_question.ask(question, deadline=deadline)
        if isinstance(answer, ToolResult):
            return answer
        spec_id = asked_question.one_dataset(answer)
        if spec_id is None or deadline.remaining() < asked_question.MIN_READ_S:
            return asked_question.unread_answer(answer)
    assert spec_id is not None
    result = await _read(
        spec_id,
        scope=scope,
        stat_vars=stat_vars,
        breakdown=breakdown,
        place_types=place_types,
        deadline=deadline,
        admission=admission,
    )
    return result if answer is None else asked_question.with_reading(result, answer)


async def _read(
    spec_id: str,
    *,
    scope: GetDataScope | None,
    stat_vars: StatVarsReading,
    breakdown: Breakdown | None,
    place_types: bool,
    deadline: CallDeadline,
    admission: Admission,
) -> ToolResult:
    """`get_data`'s result for the dataset `spec_id`, changed as the call asks."""
    config = settings()
    if changes_dataset(scope=scope, stat_vars=stat_vars, breakdown=breakdown):
        return await read_asked(
            client=get_client(),
            spec_id=spec_id,
            scope=scope,
            stat_vars=stat_vars,
            breakdown=breakdown,
            settings=config,
            writer=current_writer(),
            deadline=deadline,
            place_types=place_types,
            background=admission == BACKGROUND_LOAD,
            starts_only=admission == BACKGROUND_ADMISSION,
        )
    if admission == BACKGROUND_ADMISSION:
        # This call asks dfo-apis to build the version ahead of the run
        # (`harness.pipeline.early_mint`) and answers once dfo-apis has answered.
        return await version_path.request_in_background(
            client=get_client(), dataset_id=spec_id, deadline=deadline
        )
    return await version_path.read_stored_version(
        client=get_client(),
        dataset_id=spec_id,
        settings=config,
        writer=current_writer(),
        deadline=deadline,
        place_types=place_types,
        background=admission == BACKGROUND_LOAD,
    )
