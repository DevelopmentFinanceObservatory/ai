"""Route 4 parts of a flow dataset, with the definition route 6 stores for it.

A test states a flow dataset as the parties it binds on each role column, the named
set it reads as its members on a column, and the member count of each column it leaves
open. `flow_part` is the `/v2` part route 4 describes it with: one name per party,
each member of a named set stating the set's node as `member_of`, and one
`entity_axes` entry per open column. `flow_definition` is the definition route 6
stores for it: the parties keyed by public role, and the open columns as
`open_roles`. `FlowDataset` holds both, as a pin the session holds
(`FlowDataset.pin`), and as the dataset dfo-apis serves (`FlowDataset.stored`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from harness.plan.search.answer import spec_block_view
from harness.plan.search.part_reads import asked_rows
from harness.plan.state.plan_slots import PinSource
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import StubDataset

# The `/v2` name kind, and the public role, of each role column.
_KINDS = {"origin": "provider", "destination": "recipient", "observationAbout": "place"}
_PUBLIC = {"origin": "provider", "destination": "recipient", "observationAbout": "place"}


@dataclass(frozen=True)
class FlowDataset:
    """The flow dataset `spec_id`, described by `sentence` over `years`: `entities` the
    parties it binds (`{role, label, ref}`, `role` a role column, with `asked` where
    the question's words named the party), `groups` the named
    set it reads as its members on a column (`{label, ref}`, by column), `totals` the
    named set whose published total it reads on a column (`{label, ref}`, by column),
    and `open_counts` the member count of each column it leaves open, by column."""

    spec_id: str
    sentence: str
    entities: Sequence[Mapping[str, Any]] = ()
    groups: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    totals: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    open_counts: Mapping[str, int] = field(default_factory=dict)
    years: tuple[int, int] = (2015, 2024)

    @property
    def part(self) -> dict[str, Any]:
        """The `definite` route 4 part describing this dataset (`flow_part`)."""
        return flow_part(self)

    @property
    def definition(self) -> dict[str, Any]:
        """The definition route 6 stores for this dataset (`flow_definition`)."""
        return flow_definition(self)

    def pin(self) -> PinSource:
        """This dataset held as a settled `/v2` part the planner was shown, its block
        holding the rows the question's words bound (`_bound_refs`), as a search's
        digest holds them (`harness.pipeline.answer_digest`)."""
        part = self.part
        block = spec_block_view(part)
        if rows := asked_rows(block):
            block["_bound_refs"] = [row.model_dump(mode="json") for row in rows]
        return PinSource(
            block=block,
            answer=part,
            definition=self.definition,
            settled=True,
        )

    def stored(self) -> StubDataset:
        """This dataset as dfo-apis' routes serve it."""
        return StubDataset(part=self.part, definition=self.definition)


def flow_part(dataset: FlowDataset) -> dict[str, Any]:
    """The `definite` route 4 part describing `dataset`: a name per party, each member
    of a named set on its column stating the set as `member_of`, the set itself as an
    asked name, a published total stating its set as `total_of`, the US dollar unit, and an `entity_axes` entry per open column."""
    names: list[dict[str, Any]] = []
    for column, group in dataset.groups.items():
        names.append(
            {
                "about": f"{column}:",
                "kind": _KINDS.get(column, "place"),
                "label": group["label"],
                "node": group["ref"],
                "origin": "asked",
            }
        )
    for column, total in dataset.totals.items():
        names.append(
            {
                "about": f"{column}:",
                "kind": _KINDS.get(column, "place"),
                "label": total["label"],
                "node": total["ref"],
                "total_of": total["ref"],
                "origin": "served",
            }
        )
    for entity in dataset.entities:
        column = entity["role"]
        group = dataset.groups.get(column)
        names.append(
            {
                "kind": _KINDS.get(column, "place"),
                "label": entity["label"],
                "node": entity["ref"],
                "origin": "asked" if entity.get("asked") else "served",
            }
            | ({"member_of": group["ref"]} if group is not None else {"about": f"{column}:"})
        )
    names.append(
        {
            "about": "unit:",
            "kind": "unit",
            "label": "US dollars",
            "node": "usd",
            "origin": "assumed",
        }
    )
    start, end = dataset.years
    part: dict[str, Any] = {
        "index": 0,
        "status": "definite",
        "dataset": {"id": dataset.spec_id, "href": f"/v2/datasets/{dataset.spec_id}"},
        "sentence": dataset.sentence,
        "coverage": {"kind": "exact", "from": start, "to": end, "rows": end - start + 1},
        "members": {"count": 1, "exact": True, "served": 1},
        "names": names,
        "alternatives": [],
        "warnings": [],
    }
    if dataset.open_counts:
        part["entity_axes"] = [
            {"role": _PUBLIC.get(column, column), "members": count}
            for column, count in dataset.open_counts.items()
        ]
    return part


def flow_definition(dataset: FlowDataset) -> dict[str, Any]:
    """The definition route 6 stores for `dataset`: the parties it binds keyed by public
    role, each column it leaves open as an open role, and its years as a range."""
    roles: dict[str, list[str]] = {}
    for column, total in dataset.totals.items():
        roles.setdefault(_PUBLIC.get(column, column), []).append(total["ref"])
    for entity in dataset.entities:
        roles.setdefault(_PUBLIC.get(entity["role"], entity["role"]), []).append(entity["ref"])
    start, end = dataset.years
    definition: dict[str, Any] = identity_v2.made(
        family="provenance/OECDDAC2A@FinancialFlow|amount|measuredValue|Nominal|",
        shape={"measure": "amount", "population_type": "FinancialFlow"},
        roles=roles,
        window={"kind": "range", "from": start, "to": end},
    )
    if dataset.open_counts:
        definition["open_roles"] = sorted(
            _PUBLIC.get(column, column) for column in dataset.open_counts
        )
    return definition
