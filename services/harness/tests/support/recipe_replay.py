"""The recipe-replay scene, wire fixtures and tool stand-ins."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from analysis_mcp.runner import verbs
from common.materialisation.frame_name import WITHOUT_PARTY_TOTALS, frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord, normal_groupby
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.service.call_limit import CallDeadline
from common.service.caller import CALLER_PRINCIPAL_HEADER, SURFACE_HEADER, vouched_caller_headers
from data_mcp.get_data.mint import RootMint
from data_mcp.upstream.operations import QueuedOperation
from dfo_frame_grammar import Frame, frame_sha256, mint_content_version
from fastmcp.tools import ToolResult
from harness.cards.rolling.recipe_replay import Pending, Refused, Replayed, replay_recipe

from ..replay_support import (
    FIRST,
    FIRST_VALUES,
    OPTIONS,
    SPEC,
    FakeApis,
    reporter_frame,
    reporter_rows,
)
from ..runner_frames import result_table

_TOOLS = {
    "filter": verbs.filter_verb,
    "growth": verbs.growth,
    "join": verbs.join,
    "resolve_anchor": verbs.resolve_anchor,
}


# A second dataset, minted from the same frame as `SPEC`.
BESIDE = "spec_" + "b" * 32


# Keeps the last two years to the latest.
_SINCE = {
    "kind": "ordered_threshold",
    "column": "time_period",
    "op": "gte",
    "rolling": {"anchor": "latest", "offset": -1, "rule": "half1"},
}


_KEPT = ["dcid:FRA", "dcid:GBR"]


class Tools:
    """The replayer's tool client over analysis-mcp's functions, recording each call.
    `answers` replaces a tool's answer, and `after` runs once a call has returned."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.answers: dict[str, Any] = {}
        self.after: Any = None

    async def __call__(self, *, name: str, arguments: Mapping[str, object]) -> Any:
        self.calls.append((name, copy.deepcopy(dict(arguments))))
        answer = self.answers.get(name) or await _TOOLS[name](**arguments)
        if self.after is not None:
            self.after(name)
        return answer

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def arguments(self, name: str) -> dict[str, Any]:
        (arguments,) = [arguments for called, arguments in self.calls if called == name]
        return arguments


class Dataset:
    """data-mcp's root mint for one dataset: registers the current frame under the
    current version's pair, or a groupby mint's under the pair `frame_ref_for` names
    its groupby by, and writes its mint record. `answers` are returned first, one for each call. `others`
    holds the frame of any other dataset, by spec id. With `names_groupby` off, a
    groupby mint registers under the version's own pair, as data-mcp did before
    `frame_ref_for` named a groupby. With `sorts_by` off, a groupby mint is recorded with
    `by` in the order the record holds, as data-mcp did before it sorted `by`. A mint with `without_party_totals` names the cut in its pair. With an
    `enrichment_stamp`, a mint also names its columns and the stamp in its pair and keeps
    the stamp in its record, as data-mcp does for a flow root minted with kinds. With an
    `artifact_digest`, a mint other than the default rendering also names its columns and
    the digest in its pair and keeps the digest in its record, as data-mcp does for a
    mint whose manifest lists the file it reads (`data_mcp.frames.register._ref_or_refusal`)."""

    def __init__(self, store: InMemoryMaterialisationStore) -> None:
        self.names_groupby = True
        self.sorts_by = True
        self.enrichment_stamp: str | None = None
        self.artifact_digest: str | None = None
        self._store = store
        self.content_version = FIRST
        self.frame: Frame = reporter_frame(FIRST_VALUES)
        self.minted: list[MintRecord] = []
        # Every mint record this mint wrote, in order.
        self.records: list[MintRecord] = []
        self.answers: list[QueuedOperation | ToolResult] = []
        self.others: dict[str, Frame] = {}

    async def __call__(
        self, record: MintRecord, *, deadline: CallDeadline
    ) -> RootMint | QueuedOperation | ToolResult:
        del deadline
        self.minted.append(record)
        if self.answers:
            return self.answers.pop(0)
        dataset = FrameRef(spec_id=record.dataset.spec_id, content_version=self.content_version)
        options = record.options
        if self.sorts_by and (groupby := options.get("groupby")) is not None:
            options = options | {"groupby": normal_groupby(groupby)}
        ref = frame_ref_for(
            spec_id=dataset.spec_id,
            content_version=dataset.content_version,
            columns=(
                tuple(record.options.get("columns") or ())
                if self.enrichment_stamp is not None or self.artifact_digest is not None
                else ()
            ),
            groupby=options.get("groupby") if self.names_groupby else None,
            without_party_totals=options.get(WITHOUT_PARTY_TOTALS) is True,
            enrichment_stamp=self.enrichment_stamp,
            artifact_digest=self.artifact_digest,
        )
        trace = MaterialisationTrace(
            upstream_trace={
                "graph_revision": "rev_test",
                "source_revisions": [{"source": "test", "revision": ref.content_version}],
                "facets": [],
                "conversion": None,
            },
            spec_id=ref.spec_id,
            content_version=ref.content_version,
        )
        frame = self.others.get(ref.spec_id, self.frame)
        await self._store.put(ref, frame=frame, trace=trace, writer="test")
        count = len(set(frame.table.column("stat_var").to_pylist()))
        written = MintRecord(
            frame=ref,
            dataset=dataset,
            options=options,
            scope=record.scope,
            stat_var_count=count,
            enrichment_stamp=self.enrichment_stamp,
            artifact_digest=None if ref == dataset else self.artifact_digest,
        )
        await self._store.put_mint_record(written)
        self.records.append(written)
        return RootMint(frame=ref, dataset=dataset)

    def move(self, values: Mapping[str, Mapping[str, float]]) -> None:
        """Serve `values` as the dataset's next version."""
        self.serve(reporter_frame(values))

    def serve(self, frame: Frame) -> None:
        """Serve `frame` as the dataset's next version, named by its canonical bytes."""
        self.content_version = mint_content_version(frame_sha256=frame_sha256(frame))
        self.frame = frame


def _ref(result: ToolResult) -> FrameRef:
    assert result.is_error is False, result.content
    content = result.structured_content
    assert content is not None
    return FrameRef(spec_id=content["spec_id"], content_version=content["content_version"])


class Scene:
    """One dataset, the tools, apis, and a recipe the runner stored from the first
    version."""

    def __init__(self, store: InMemoryMaterialisationStore, runner: Any) -> None:
        self.store = store
        self.dataset = Dataset(store)
        self.tools = Tools()
        self.apis = FakeApis(runner)

    async def root(self, options: Mapping[str, Any] = OPTIONS, *, spec_id: str = SPEC) -> FrameRef:
        placeholder = FrameRef(spec_id=spec_id, content_version=FIRST)
        minted = await self.dataset(
            MintRecord(frame=placeholder, dataset=placeholder, options=dict(options)),
            deadline=CallDeadline.after(60.0),
        )
        assert isinstance(minted, RootMint)
        self.dataset.minted.clear()
        return minted.frame

    async def fixed(self, options: Mapping[str, Any] = OPTIONS) -> tuple[FrameRef, dict[str, Any]]:
        """A filter to two reporters, then their growth from 2019 to 2022."""
        kept = _ref(
            await verbs.filter_verb(
                frame_ref=(await self.root(options)).model_dump(),
                predicates=[{"kind": "category_match", "column": "reporter", "values": _KEPT}],
            )
        )
        return await self.stored(
            _ref(
                await verbs.growth(
                    frame_ref=kept.model_dump(),
                    window_start="2019",
                    window_end="2022",
                    entity_by=("reporter",),
                )
            )
        )

    async def rolling(
        self, options: Mapping[str, Any] = OPTIONS
    ) -> tuple[FrameRef, dict[str, Any]]:
        """The growth of every reporter over the three years to the latest."""
        root = await self.root(options)
        populations = [{"spec_id": SPEC, "bindings": {}}]
        anchor = await verbs.resolve_anchor(populations=populations, roots=[root.model_dump()])
        assert anchor.structured_content is not None
        assert anchor.structured_content["period"] == "2022"
        return await self.stored(
            _ref(
                await verbs.growth(
                    frame_ref=root.model_dump(),
                    window_start="2019",
                    window_end="2022",
                    entity_by=("reporter",),
                    rolling={
                        "window_start": {"anchor": "latest", "offset": -3, "rule": "half1"},
                        "window_end": {"anchor": "latest", "offset": 0, "rule": "half1"},
                        "population": populations,
                    },
                    anchor_key=anchor.structured_content["anchor_key"],
                )
            )
        )

    async def since(self, root: FrameRef, *, spec_ids: Sequence[str]) -> FrameRef:
        """The rows of `root` from the year before the latest that the datasets
        `spec_ids` hold, as a rolling filter."""
        populations = [{"spec_id": spec_id, "bindings": {}} for spec_id in spec_ids]
        roots = [(await self.root(spec_id=spec_id)).model_dump() for spec_id in spec_ids]
        anchor = (
            await verbs.resolve_anchor(populations=populations, roots=roots)
        ).structured_content
        assert anchor is not None
        return _ref(
            await verbs.filter_verb(
                frame_ref=root.model_dump(),
                predicates=[{**_SINCE, "value": str(int(anchor["period"]) - 1)}],
                rolling={"population": populations},
                anchor_key=anchor["anchor_key"],
            )
        )

    async def joined(
        self, left: FrameRef, right: FrameRef, *, join_keys: Sequence[str] = ()
    ) -> FrameRef:
        """`left` joined with `right` on `join_keys`, auto-detected when empty."""
        return _ref(
            await verbs.join(
                frame_ref=left.model_dump(),
                right_frame_ref=right.model_dump(),
                join_keys=tuple(join_keys),
            )
        )

    async def rolling_beside_fixed(self) -> tuple[FrameRef, dict[str, Any]]:
        """A rolling filter on `SPEC` joined with the whole of `_BESIDE`."""
        self.dataset.others[BESIDE] = Frame.build(
            role_keys=["reporter"], rows=reporter_rows(FIRST_VALUES, stat_var="dcid:Population")
        )
        kept = await self.since(await self.root(), spec_ids=[SPEC])
        beside = await self.root(spec_id=BESIDE)
        return await self.stored(await self.joined(kept, beside))

    async def stored(self, ref: FrameRef) -> tuple[FrameRef, dict[str, Any]]:
        """`ref` and the recipe the runner stored with it."""
        recipe = await self.apis.held_recipe((ref.spec_id, ref.content_version))
        assert recipe is not None
        return ref, recipe

    def published_from_the_store(self, recipe: Mapping[str, Any]) -> dict[str, Any]:
        """`recipe` as one published from the store before the runner held it: each
        root is the whole mint record the store holds for it, with the StatVar count,
        the enrichment stamp and the file digest the runner's recipes leave out."""
        roots = [
            next(
                held
                for held in self.dataset.records
                if held.dataset.model_dump() == root["dataset"] and held.options == root["options"]
            ).model_dump(mode="json")
            for root in recipe["roots"]
        ]
        return {**recipe, "roots": roots}

    async def replay(
        self, recipe: Mapping[str, Any], **arguments: Any
    ) -> Replayed | Pending | Refused:
        async with self.apis.client() as client:
            return await replay_recipe(
                recipe,
                **{
                    "deadline": CallDeadline.after(60.0),
                    "call_tool": self.tools,
                    "store": self.store,
                    "apis": client,
                    "mint_root": self.dataset,
                    "surface": "studio",
                    **arguments,
                },
            )

    async def growth_of(self, frame: FrameRef) -> dict[str, float]:
        """Each reporter's value in the rows the runner stored for `frame`."""
        rows = (await result_table(frame)).to_pylist()
        return {row["reporter"]: row["value"] for row in rows}


type Wire = tuple[frozenset[tuple[str, str]], ...]


def shared_wire(surface: str) -> Wire:
    """What shared work serving `surface` puts on the wire (`wire_identity`): the
    principal and the surface on an in-process dfo-apis call, and nothing on one
    to a door that names the caller an allowance counts against."""
    return (
        frozenset({(CALLER_PRINCIPAL_HEADER, "p"), (SURFACE_HEADER, surface)}),
        frozenset(),
    )


SHARED_WIRE: Wire = shared_wire("studio")


def wire_identity() -> Wire:
    """The identity headers the current context sends on an in-process dfo-apis
    call of a process holding principal `p`, to a door that only logs the caller
    and to one that names it."""
    return (
        frozenset(vouched_caller_headers("p").items()),
        frozenset(vouched_caller_headers("p", caller_required=True).items()),
    )
