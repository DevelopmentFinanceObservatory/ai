"""Node lookup client: dcids to node envelopes, via apis' typed node batch.

`describe_nodes` reads every dcid it is given through the node batch route,
`GET /internal/graph/nodes?id=` (each item's `detail`) with the v2 graph on and
`POST /api/graph/nodes` with it off, up to
`_MAX_DCIDS_PER_REQUEST` per request, and validates each entry through the generated
`data_mcp.upstream.graph_wire` models. An entry is one envelope per kind (`ref`, `label`, `kind`,
`types`, `description`, `links`, `gaps`, `built_from` and the kind's block), or a
`NotHeldEntry` for a dcid this deployment's graph does not hold. A failed request fails the
whole call. A ref that is not a dcid (`common.apis.dcid.is_dcid`) is never sent, since the
route refuses the whole batch for it; it is answered as a `NotHeldEntry`.

`variable_text` is the line that stands for a variable in planner text: its `description`,
else a line composed from its card's `definition`.

Like `resolution.py`, this module returns plain data and never imports
`data_mcp.refusals.refusal`; the calling tool owns the refusal grammar, and every exception is
left to propagate.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Sequence

from common.apis.dcid import bare_dcid, is_dcid

from data_mcp.upstream.client import GRAPH_PREFIX, UpstreamClient
from data_mcp.upstream.graph_v2 import TYPED_NODES, NotHeldNode, TypedNodeBatch
from data_mcp.upstream.graph_wire import (
    AggregateNode,
    CodeNode,
    CodeSystemNode,
    ContinentalUnionNode,
    ContinentNode,
    CountryNode,
    DatasetNode,
    GroupNode,
    NodeRef,
    NodeResponse,
    NodesResponse,
    NotHeldEntry,
    OrganisationNode,
    OtherNode,
    PlaceOtherNode,
    ProvenanceNode,
    SourceNode,
    StatVarNode,
    SubregionNode,
    UnitNode,
    VariableDefinition,
)
from data_mcp.upstream.holder import get_client

_NODES_ROUTE = f"{GRAPH_PREFIX}/nodes"

# The door's own published limit on `POST /api/graph/nodes`' `dcids` list
# (`caps.max_node_batch_dcids`).
_MAX_DCIDS_PER_REQUEST = 50

HeldNode = (
    StatVarNode
    | CodeSystemNode
    | CodeNode
    | GroupNode
    | CountryNode
    | ContinentNode
    | SubregionNode
    | ContinentalUnionNode
    | PlaceOtherNode
    | OrganisationNode
    | AggregateNode
    | UnitNode
    | SourceNode
    | DatasetNode
    | ProvenanceNode
    | OtherNode
)

NodeOutcome = HeldNode | NotHeldEntry


async def _batch(client: UpstreamClient, dcids: list[str]) -> list[NodeOutcome]:
    if not client.v2_graph_enabled:
        response = await client.request(
            "POST", _NODES_ROUTE, route=_NODES_ROUTE, json={"dcids": dcids}
        )
        return NodesResponse.model_validate(response.json()).nodes

    response = await client.request("GET", TYPED_NODES, route=TYPED_NODES, params={"id": dcids})
    items = TypedNodeBatch.model_validate(response.json()).items
    return [
        NotHeldEntry(ref=item.id, status="not_held")
        if isinstance(item, NotHeldNode)
        else NodeResponse.model_validate(item.detail).root
        for item in items
    ]


async def describe_nodes(
    dcids: Sequence[str], *, client: UpstreamClient | None = None
) -> dict[str, NodeOutcome]:
    """Read every dcid in `dcids` through the node batch route, keyed by dcid.

    Args:
        dcids: The refs to look up. Deduplicated order-preservingly before dispatch, so
            the returned mapping carries one entry per unique ref, in that order. Only
            refs that are dcids are sent, each without its `dcid:` marker.
        client: An explicit upstream client for an offline replay.

    Returns:
        ref, as given -> the node's envelope, or a `NotHeldEntry` for a dcid the graph does
        not hold and for a ref that is not a dcid.

    Raises:
        UpstreamError: a batch request failed. Propagates the first failure in dcid order,
            mirroring `resolution.py`'s own rule: a caller sees exactly one exception.
        pydantic.ValidationError: a 2xx body did not match the generated wire models.
        ValueError: a 2xx body answered a different number of dcids, or an entry named a
            different dcid than the one requested.
    """
    unique_refs = list(dict.fromkeys(dcids))
    bare = {ref: bare_dcid(ref) for ref in unique_refs}
    unique_dcids = list(dict.fromkeys(dcid for dcid in bare.values() if is_dcid(dcid)))
    chunks = list(itertools.batched(unique_dcids, _MAX_DCIDS_PER_REQUEST, strict=False))
    if not chunks:
        return {ref: NotHeldEntry(ref=ref, status="not_held") for ref in unique_refs}
    client = client or get_client()
    responses = await asyncio.gather(
        *(_batch(client, list(chunk)) for chunk in chunks), return_exceptions=True
    )
    outcomes: dict[str, NodeOutcome] = {}
    for chunk, entries in zip(chunks, responses, strict=True):
        if isinstance(entries, BaseException):
            raise entries
        # `strict=True` turns a length mismatch into a `ValueError` instead of attributing
        # one dcid's entry to another.
        for dcid, entry in zip(chunk, entries, strict=True):
            if entry.ref != dcid:
                # A body describing a different node is not this dcid's answer; storing it
                # under the dcid asked for would show the model a wrong identity.
                raise ValueError(
                    f"the nodes route answered {entry.ref!r} for a request for {dcid!r}"
                )
            outcomes[dcid] = entry
    return {
        ref: outcomes.get(bare[ref], NotHeldEntry(ref=ref, status="not_held"))
        for ref in unique_refs
    }


def variable_text(node: StatVarNode) -> str | None:
    """The line that stands for `node` in planner text: its `description`, else one line
    composed from its definition; `None` when it has neither."""
    return node.description or definition_line(node.stat_var.definition)


def definition_line(definition: VariableDefinition) -> str | None:
    """One plain line naming what a variable measures, from its card's definition.

    `Measures <measured property> of <population type> as <measure>; <property> <value>.`
    Each part takes its label, else its dcid, and a part the card does not name is left out.
    `None` when the definition names no part.
    """
    subject = " of ".join(
        node_name(part)
        for part in (definition.measured_property, definition.population_type)
        if part is not None
    )
    if definition.measure is not None:
        measure = definition.measure.label
        subject = f"{subject} as {measure}" if subject else measure
    clauses = [f"Measures {subject}"] if subject else []
    clauses += [
        f"{node_name(c.property)} {node_name(c.value)}" for c in definition.constraints or ()
    ]
    return "; ".join(clauses) + "." if clauses else None


def node_name(ref: NodeRef) -> str:
    """A node's label, or its ref when it has none."""
    return ref.label or ref.ref
