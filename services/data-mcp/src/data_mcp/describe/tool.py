"""The `describe` tool: what a graph identifier that another tool's digest shows means."""

from __future__ import annotations

from typing import Annotated

from common.apis.dcid import DCID_MAX_LENGTH, bare_dcid, has_dot_segment, is_dcid
from common.mcp.refusal import shape_mismatch_detail
from fastmcp.tools import ToolResult
from pydantic import Field, ValidationError

from data_mcp.describe.digest import render_describe_digest
from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error, to_tool_result
from data_mcp.upstream import nodes as node_lookup
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.graph_wire import NotHeldEntry

DESCRIBE_ID_CAP = 8


def _cap_and_grammar_refusal(ids: list[str]) -> ToolResult | None:
    if len(ids) == 0:
        return to_tool_result(
            ToolRefusal.request_invalid(
                tool="describe", pointer="/ids", detail="at least one dcid per call"
            )
        )
    if len(ids) > DESCRIBE_ID_CAP:
        return to_tool_result(
            ToolRefusal.request_invalid(
                tool="describe",
                pointer="/ids",
                detail=f"at most {DESCRIBE_ID_CAP} dcids per call, got {len(ids)}",
            )
        )
    for index, dcid in enumerate(ids):
        # The node batch route refuses a whole batch for one malformed dcid, so each id is checked
        # here and the refusal names it.
        if not is_dcid(dcid):
            return to_tool_result(
                ToolRefusal.request_invalid(
                    tool="describe",
                    pointer=f"/ids/{index}",
                    detail=(
                        f"{dcid!r} is not a well-formed dcid; expected one or more "
                        "'/'-separated segments of letters, digits, '_', '.', or '-', "
                        f"in at most {DCID_MAX_LENGTH} characters"
                    ),
                )
            )
        # The grammar admits dots inside a segment, but a segment that is exactly `.` or `..` is
        # never a dcid, and the route would call it unheld.
        if has_dot_segment(dcid):
            return to_tool_result(
                ToolRefusal.request_invalid(
                    tool="describe",
                    pointer=f"/ids/{index}",
                    detail=(
                        f"{dcid!r} is not a well-formed dcid; a '/'-separated segment "
                        "of exactly '.' or '..' is never valid"
                    ),
                )
            )
    return None


async def describe(
    ids: Annotated[
        list[str],
        Field(
            min_length=1,
            max_length=DESCRIBE_ID_CAP,
            description=(
                f"1..{DESCRIBE_ID_CAP} ids to describe, read out of another tool's "
                "digest -- never invented."
            ),
        ),
    ],
) -> ToolResult:
    """Describe what one or more graph identifiers mean.

    Call this on a dcid you read out of `search`'s or `get_data`'s own
    digest -- never on one you invented. Pass 1 to 8 ids per call.

    Every node comes back with its label, kind and description, plus what
    its kind carries:
      - a StatVar: what it measures, the roles it declares, the years held
        and its sources.
      - a source, dataset or provenance node: its publisher, licence and
        licence type, freshness, and url.
      - a place: what it's contained in, and a region's member count.
      - a group: its membership authority and member count.
      - an organisation or aggregate: the roles it can fill.
      - a code, code system or unit: what it codes or measures.
      - any other node: its types.
    A value the graph does not record is left out.

    Labels return in English, whatever language the query was in.

    A dcid this deployment's graph does not hold refuses `node_not_held`,
    naming every such dcid -- but any dcid in the same call that did
    resolve is still described in this reply's content. Every other
    failure (a malformed dcid, too many dcids, an upstream outage) fails
    the whole call.

    Args:
        ids: The ids to describe, 1 to 8 per call.

    Returns:
        A digest: one block per dcid, shaped by its node type, plus a
        trailing note for any dcid this deployment's graph does not hold.
    """
    # Other tools' refusals quote a ref behind `ENTITY_DCID_MARKER`, e.g. `dcid:sdg/DC_TOF_HLTHL`.
    ids = [bare_dcid(dcid) for dcid in ids]
    refusal = _cap_and_grammar_refusal(ids)
    if refusal is not None:
        return refusal

    try:
        outcomes = await node_lookup.describe_nodes(ids)
    except UpstreamError as exc:
        return to_tool_result(from_upstream_error(exc, tool="describe"))
    except (ValueError, KeyError, TypeError, ValidationError) as exc:
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail=shape_mismatch_detail("node response", exc)
            )
        )

    unique_ids = list(dict.fromkeys(ids))
    unheld = [dcid for dcid in unique_ids if isinstance(outcomes[dcid], NotHeldEntry)]
    held_present = len(unheld) < len(unique_ids)
    digest = render_describe_digest(dcids=ids, outcomes=outcomes)

    if not unheld:
        nodes = []
        for dcid in unique_ids:
            node = outcomes[dcid]
            # Guaranteed by `unheld` being empty.
            assert not isinstance(node, NotHeldEntry)
            nodes.append(node.model_dump(mode="json", by_alias=True))
        # The combined server drops structured content from a successful result, so the digest must
        # stand alone for an outside model.
        return ToolResult(content=digest, structured_content={"nodes": nodes}, is_error=False)

    node_refusal = ToolRefusal.node_not_held(dcids=unheld)
    if held_present:
        return to_tool_result(node_refusal, preamble=digest)
    return to_tool_result(node_refusal)
