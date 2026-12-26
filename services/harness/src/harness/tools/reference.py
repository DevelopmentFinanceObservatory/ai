"""The orchestrator's `get_skill`, `explain_dfo` and `sources` tools, and dfo-faq,
the published skill a question about DFO itself is answered from.

The orchestrator's `explain_dfo` reads the packaged FAQ when bundled guides
are enabled and uses data-mcp's `get_skill` on older deployments.

The counts of what DFO holds come from the live search catalogue, read
by `data_mcp.upstream.catalogue_counts.read_catalogue_counts` (`read_counts`), the reader
data-mcp's `sources` tool opens its digest with, so `explain_dfo` quotes the
figures `describe("sources")` quotes. It calls no tool, and the source catalogue
plays no part in it.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from types import FunctionType
from typing import TYPE_CHECKING, Annotated, Any

from common.mcp.refusal import RetryMode, refusal_code
from data_mcp.settings import settings as data_settings
from data_mcp.skills.tool import read_bundled_dfo_faq
from data_mcp.upstream.catalogue_counts import (
    COUNTS_UNAVAILABLE,
    counts_sentence,
    read_catalogue_counts,
)
from data_mcp.upstream.errors import UpstreamError
from pydantic import Field

from harness.pipeline.contracts import HarnessCode
from harness.pipeline.surface.skills import DFO_FAQ_SKILL_ID, GET_SKILL
from harness.pipeline.surface.tool_surface import ToolSurface, ToolSurfaceUnavailableError
from harness.tools.budgets import failed, service_failed, spend
from harness.tools.call import OrchestratorCall

if TYPE_CHECKING:
    from harness.tools.build import ToolContext

logger = logging.getLogger(__name__)

# data-mcp's catalogue of what DFO holds and each dataset's documentation.
SOURCES = "sources"

# The reply when this deployment serves no Skills API or no dfo-faq.
CANNOT_DESCRIBE_DFO = (
    "I can't describe the Development Finance Observatory on this deployment, "
    "because its description is not published here. I can still look up data for you."
)
# The reply when the read did not complete, or the reply drafted from it came
# back empty. Asking again can succeed.
DFO_FAQ_NOT_READ = (
    "I couldn't read the description of the Development Finance Observatory just "
    "now. Please ask again in a moment."
)
# Refusals that mean this deployment does not serve dfo-faq at all.
_NOT_SERVED = frozenset({"capability_unavailable", "skill_not_found"})


@dataclass(frozen=True)
class DfoFaqUnavailable:
    """dfo-faq could not be read; `reply` is what to say in its place."""

    reply: str


async def read_dfo_faq(surface: ToolSurface | None) -> str | DfoFaqUnavailable:
    """dfo-faq's body, or why it could not be read.

    A deployment with no surface, no Skills API or no dfo-faq answers
    `CANNOT_DESCRIBE_DFO`. Any other refusal, or a call that never
    completed, answers `DFO_FAQ_NOT_READ`, as the planner's skill tool
    answers a call that did not complete with a sentence and carry on.
    """
    if data_settings().use_bundled_skills:
        try:
            return read_bundled_dfo_faq()
        except (OSError, UnicodeError) as exc:
            logger.warning("bundled dfo-faq could not be read: %s", exc)
            return DfoFaqUnavailable(DFO_FAQ_NOT_READ)
    if surface is None:
        return DfoFaqUnavailable(CANNOT_DESCRIBE_DFO)
    try:
        result = await surface.call_tool(op=GET_SKILL, arguments={"skill_id": DFO_FAQ_SKILL_ID})
    except ToolSurfaceUnavailableError as exc:
        logger.warning("get_skill(%s) did not complete: %s", DFO_FAQ_SKILL_ID, exc)
        return DfoFaqUnavailable(DFO_FAQ_NOT_READ)
    if not result.is_error:
        return result.text
    code = refusal_code(result.structured_content)
    logger.warning("get_skill(%s) refused %s: %s", DFO_FAQ_SKILL_ID, code, result.text)
    return DfoFaqUnavailable(CANNOT_DESCRIBE_DFO if code in _NOT_SERVED else DFO_FAQ_NOT_READ)


async def read_counts() -> str:
    """The counts of what DFO holds as data-mcp words them, read from the live
    search catalogue, or `COUNTS_UNAVAILABLE` when that read fails: the route
    refused (a 503 while no catalogue is published), never answered, or answered
    with a body of the wrong shape or not JSON."""
    try:
        _version, counts = await read_catalogue_counts()
    except (UpstreamError, ValueError) as exc:
        logger.warning("search catalogue counts not read: %s", exc)
        return COUNTS_UNAVAILABLE
    return counts_sentence(counts)


__all__ = [
    "CANNOT_DESCRIBE_DFO",
    "DFO_FAQ_NOT_READ",
    "DfoFaqUnavailable",
    "read_counts",
    "read_dfo_faq",
]


def build_get_skill(ctx: ToolContext) -> FunctionType:
    """The orchestrator's `get_skill` tool over `ctx`."""
    surface = ctx.surface

    async def read_skill(arguments: dict[str, Any], call: OrchestratorCall) -> dict[str, Any]:
        """data-mcp's `get_skill` text for one call, or the refusal's message.

        A call that does not complete, `harness.pipeline.surface.tool_surface`'s per-tool timeout or
        an unreachable data-mcp, is an error the model may retry, as
        `harness.pipeline.surface.skills` answers the planner, so the turn goes on. One its
        raise site marked not `retryable` answers as a server with no skills.
        """
        reads_file = "path" in arguments
        spent = spend(
            call,
            "get_skill_file" if reads_file else "get_skill",
            named="get_skill reading a file" if reads_file else "get_skill reading a first page",
        )
        if spent:
            return spent
        if surface is None:
            return failed(
                HarnessCode.TOOL_NOT_CONFIGURED, "skills are not available on this server"
            )
        try:
            result = await surface.call_tool(op=GET_SKILL, arguments=arguments)
        except ToolSurfaceUnavailableError as exc:
            logger.warning(
                "orchestrator %s(%s) did not complete: %s", GET_SKILL, dict(arguments), exc
            )
            if not exc.retryable:
                return failed(
                    HarnessCode.TOOL_NOT_CONFIGURED, "skills are not available on this server"
                )
            return failed(
                HarnessCode.TRANSIENT_UNAVAILABLE,
                f"{GET_SKILL} could not reach data-mcp just now. Call it again, or answer "
                "without this skill.",
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
            )
        if result.is_error:
            body = result.structured_content or {}
            return service_failed(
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

    return get_skill


def build_explain_dfo(ctx: ToolContext) -> FunctionType:
    """The orchestrator's `explain_dfo` tool over `ctx`."""
    dfo_faq_surface = ctx.dfo_faq_surface

    async def explain_dfo() -> dict[str, Any]:
        """What the Development Finance Observatory is and what this assistant
        can do, in general. Whether DFO has data on a topic is answered by
        searching and by `sources`, which lists its datasets. Returns DFO's
        own description and `counts`, its whole-catalogue totals; quote a
        count only from `counts`. Or returns an error saying why the
        description could not be read, which you pass on plainly."""
        faq, counts = await asyncio.gather(read_dfo_faq(dfo_faq_surface), read_counts())
        if isinstance(faq, DfoFaqUnavailable):
            if faq.reply == CANNOT_DESCRIBE_DFO:
                return failed(HarnessCode.TOOL_NOT_CONFIGURED, faq.reply)
            return failed(
                HarnessCode.TRANSIENT_UNAVAILABLE,
                faq.reply,
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
            )
        return {"explainer": faq, "counts": counts}

    return explain_dfo


def build_sources(ctx: ToolContext) -> FunctionType:
    """The orchestrator's `sources` tool over `ctx`."""
    dfo_faq_surface = ctx.dfo_faq_surface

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
            return failed(
                HarnessCode.TOOL_NOT_CONFIGURED, "the source catalogue is not available here"
            )
        # Every call counts, a transient failure and its retry included, so a
        # model that keeps retrying is stopped. The budget holds the catalogue,
        # one retry and one documentation read.
        if spent := spend(call, "sources"):
            return spent
        arguments = {} if ref is None else {"ref": ref}
        try:
            result = await dfo_faq_surface.call_tool(op=SOURCES, arguments=arguments)
        except ToolSurfaceUnavailableError as exc:
            logger.warning("orchestrator sources(%s) did not complete: %s", arguments, exc)
            if not exc.retryable:
                return failed(
                    HarnessCode.TOOL_NOT_CONFIGURED, "the source catalogue is not available here"
                )
            return failed(
                HarnessCode.TRANSIENT_UNAVAILABLE,
                "The source catalogue could not be read just now. Call sources again, or "
                "answer without it.",
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
            )
        if result.is_error:
            body = result.structured_content or {}
            return service_failed(
                body, str(body.get("message") or result.text or "the catalogue could not be read")
            )
        answer: dict[str, Any] = {"catalogue" if ref is None else "documentation": result.text}
        if ref is None and (result.structured_content or {}).get("cut"):
            answer["cut"] = True
        return answer

    return sources
