"""Node lookup: dcids to node envelopes, through apis' typed node batch."""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Sequence

from common.apis.dcid import bare_dcid, is_dcid

from data_mcp.upstream.client import UpstreamClient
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

# The batch limit of the node routes.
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
    """Read every dcid in `dcids`, keyed by the ref as given, in order.

    A ref that is not a dcid is never sent, since the route refuses the whole batch for it, and is
    answered as a `NotHeldEntry`.

    Raises:
        UpstreamError: A batch request failed. One failure fails the whole call, and the
            first in dcid order propagates.
        ValueError: A 2xx body did not match the wire models, or did not answer the dcids
            asked for.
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
        # `strict=True` turns a length mismatch into a `ValueError` instead of attributing one
        # dcid's entry to another.
        for dcid, entry in zip(chunk, entries, strict=True):
            if entry.ref != dcid:
                # Storing it under the dcid asked for would show the model a wrong identity.
                raise ValueError(
                    f"the nodes route answered {entry.ref!r} for a request for {dcid!r}"
                )
            outcomes[dcid] = entry
    return {
        ref: outcomes.get(bare[ref], NotHeldEntry(ref=ref, status="not_held"))
        for ref in unique_refs
    }


def variable_text(node: StatVarNode) -> str | None:
    """The line that stands for a variable in planner text: its `description`, else one composed
    from its definition.
    """
    return node.description or definition_line(node.stat_var.definition)


def definition_line(definition: VariableDefinition) -> str | None:
    """`Measures <measured property> of <population type> as <measure>; <property> <value>.`

    A part the definition does not name is left out.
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
    return ref.label or ref.ref
