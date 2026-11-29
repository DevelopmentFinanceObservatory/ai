"""`harness.recipe_replay`: a stored recipe computed again on newer data.

The verbs are analysis-mcp's registered tools (`analysis_mcp.verbs`), computing on
dfo-apis' analysis runner replayed from its recorded answers (`conftest.runner`),
behind a double that counts each call. The mint is `Dataset`, which registers a
dataset's current frame as data-mcp's mint does, under the version its canonical
frame names, so two tests holding different rows never send one request. apis is
`FakeApis` behind `httpx2.MockTransport`, which reads the recipe of each frame the
runner stored from it. The mounted services and data-mcp's real mint are in
`test_recipe_replay_integration.py`.
"""

from __future__ import annotations

import copy
import subprocess
import sys
from collections.abc import AsyncIterator, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import pytest
from analysis_mcp import verbs
from common.call_limit import CallDeadline
from common.caller import (
    CALLER_PRINCIPAL_HEADER,
    SURFACE_HEADER,
    conversation_caller,
    current_caller,
    current_turn,
    set_supplied_caller,
    set_supplied_turn,
    vouched_caller_headers,
)
from common.materialisation import (
    FrameIntegrityError,
    FrameRef,
    InMemoryMaterialisationStore,
    MaterialisationTrace,
    MintRecord,
    StoreUnavailable,
    normal_groupby,
    set_store,
)
from compiler.caller_clients import CallerTurn, caller_transport
from data_mcp.frame_materialisation import (
    KIND_COLUMNS,
    WITHOUT_PARTY_TOTALS,
    frame_ref_for,
)
from data_mcp.get_data_tool import RootMint
from data_mcp.operations import QueuedOperation
from dfo_frame_grammar import Frame, frame_sha256, mint_content_version
from fastmcp.tools import ToolResult
from harness.conversation import current_caller_turn, current_conversation_id, current_turn_id
from harness.recipe_replay import BUSY_RETRY_AFTER_S, Pending, Refused, Replayed, replay_recipe

from .replay_support import (
    FIRST,
    FIRST_VALUES,
    OPTIONS,
    REPORTERS,
    SECOND,
    SECOND_VALUES,
    SPEC,
    FakeApis,
    reporter_frame,
    reporter_rows,
    yearly,
)
from .runner_frames import result_table

_TOOLS = {
    "filter": verbs.filter_verb,
    "growth": verbs.growth,
    "join": verbs.join,
    "resolve_anchor": verbs.resolve_anchor,
}
# A second dataset, minted from the same frame as `SPEC`.
_BESIDE = "spec_" + "b" * 32
# Keeps the last two years to the latest.
_SINCE = {
    "kind": "ordered_threshold",
    "column": "time_period",
    "op": "gte",
    "rolling": {"anchor": "latest", "offset": -1, "rule": "half1"},
}
_KEPT = ["dcid:FRA", "dcid:GBR"]
_GROUPBY = {"by": ["reporter"], "op": "sum"}
_BUSY = SimpleNamespace(
    is_error=True,
    structured_content={
        "code": "service_unavailable",
        "retry_mode": "retry_after_delay",
        "retry_after_s": 4.0,
        "message": "busy",
    },
)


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
    `frame_ref_for` named a groupby. With `sorts_by` off, a groupby mint is sent, named
    and recorded with `by` in the order the record holds, as data-mcp did before it
    sorted `by`. A mint with `without_party_totals` names the cut in its pair. With an
    `enrichment_stamp`, a mint also names its columns and the stamp in its pair and keeps
    the stamp in its record, as data-mcp does for a flow root minted with kinds."""

    def __init__(self, store: InMemoryMaterialisationStore) -> None:
        self.names_groupby = True
        self.sorts_by = True
        self.enrichment_stamp: str | None = None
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
                if self.enrichment_stamp is not None
                else ()
            ),
            groupby=options.get("groupby") if self.names_groupby else None,
            without_party_totals=options.get(WITHOUT_PARTY_TOTALS) is True,
            enrichment_stamp=self.enrichment_stamp,
            keep_by_order=True,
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
        )
        await self._store.put_mint_record(written)
        self.records.append(written)
        return RootMint(frame=ref, dataset=dataset, options=options, stat_var_count=count)

    def move(self, values: Mapping[str, Mapping[str, float]]) -> None:
        """Serve `values` as the dataset's next version."""
        self.serve(reporter_frame(values))

    def serve(self, frame: Frame) -> None:
        """Serve `frame` as the dataset's next version, named by its canonical bytes."""
        self.content_version = mint_content_version(frame_sha256=frame_sha256(frame))
        self.frame = frame


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
async def store() -> AsyncIterator[InMemoryMaterialisationStore]:
    held = InMemoryMaterialisationStore()
    set_store(held)
    yield held
    set_store(None)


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

    async def rolling(self) -> tuple[FrameRef, dict[str, Any]]:
        """The growth of every reporter over the three years to the latest."""
        root = await self.root()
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
        self.dataset.others[_BESIDE] = Frame.build(
            role_keys=["reporter"], rows=reporter_rows(FIRST_VALUES, stat_var="dcid:Population")
        )
        kept = await self.since(await self.root(), spec_ids=[SPEC])
        beside = await self.root(spec_id=_BESIDE)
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


@pytest.fixture
def scene(store: InMemoryMaterialisationStore, runner: Any) -> Scene:
    return Scene(store, runner)


async def test_a_replay_on_moved_data_gives_the_new_frame_under_the_same_normal_form(
    scene: Scene,
) -> None:
    original, recipe = await scene.fixed()
    scene.dataset.move(SECOND_VALUES)

    replayed = await scene.replay(recipe)

    assert isinstance(replayed, Replayed), replayed
    assert replayed.frame != original
    assert replayed.normal_form_changed is False
    assert replayed.recipe["normal_form_hash"] == recipe["normal_form_hash"]
    assert replayed.recipe["replay_key"] != recipe["replay_key"]
    assert replayed.recipe["roots"][0]["dataset"] == {"spec_id": SPEC, "content_version": SECOND}
    # 2019 to 2022 is 100 to 130 in the first version and 150 to 180 in the second.
    assert await scene.growth_of(original) == pytest.approx({"dcid:FRA": 0.3, "dcid:GBR": 0.15})
    assert await scene.growth_of(replayed.frame) == pytest.approx(
        {"dcid:FRA": 0.2, "dcid:GBR": 0.1}
    )
    # The root is minted as recorded, and a tree of fixed periods resolves no anchor.
    assert scene.dataset.minted == [MintRecord.model_validate(recipe["roots"][0])]
    assert scene.tools.names == ["filter", "growth"]


type Wire = tuple[frozenset[tuple[str, str]], ...]


def shared_wire(surface: str) -> Wire:
    """What shared work serving `surface` puts on the wire (`wire_identity`): the
    surface alone to the MCP servers, the principal and the surface on an
    in-process dfo-apis call, and nothing on one to a door that names the caller
    an allowance counts against."""
    return (
        frozenset({(SURFACE_HEADER, surface)}),
        frozenset({(CALLER_PRINCIPAL_HEADER, "p"), (SURFACE_HEADER, surface)}),
        frozenset(),
    )


SHARED_WIRE: Wire = shared_wire("studio")


def wire_identity() -> Wire:
    """The identity headers the current context sends: on the harness's MCP
    requests (`current_caller_turn` through `caller_transport`), then on an
    in-process dfo-apis call of a process holding principal `p`, to a door that
    only logs the caller and to one that names it."""
    caller = current_caller_turn()
    mcp = caller_transport(
        "http://mcp.test/mcp",
        caller=caller.caller,
        turn=caller.turn,
        surface=caller.surface,
        auth=None,
    )
    return (
        frozenset(mcp.headers.items()),
        frozenset(vouched_caller_headers("p").items()),
        frozenset(vouched_caller_headers("p", caller_required=True).items()),
    )


@pytest.mark.parametrize("surface", ["studio", "website"])
async def test_a_replays_verbs_name_no_caller_or_turn_of_the_request_that_started_it(
    scene: Scene, surface: str
) -> None:
    """Every slot reaching a node joins one task, so the verbs it calls carry no
    caller or turn, supplied or from the conversation the MCP clients read:
    neither belongs to the shared work. They name the surface the replay serves
    on the MCP hop and to dfo-apis, `website` for a share the website refreshes,
    and nothing to a door that names the caller."""
    _, recipe = await scene.fixed()
    scene.dataset.move(SECOND_VALUES)
    seen: list[tuple[str, str | None, str | None, CallerTurn, Wire]] = []
    scene.tools.after = lambda name: seen.append(
        (name, current_caller(), current_turn(), current_caller_turn(), wire_identity())
    )
    set_supplied_caller(conversation_caller("user-1/conv-a"))
    set_supplied_turn("tr_" + "1" * 16)
    current_conversation_id.set("user-1/conv-a")
    current_turn_id.set("tr_" + "1" * 16)
    assert current_caller_turn().caller is not None  # the control: the request names it

    replayed = await scene.replay(recipe, surface=surface)

    assert isinstance(replayed, Replayed), replayed
    assert seen == [
        ("filter", None, None, CallerTurn(None, None, surface), shared_wire(surface)),
        ("growth", None, None, CallerTurn(None, None, surface), shared_wire(surface)),
    ]


@pytest.mark.parametrize(
    "recorded",
    [
        OPTIONS | {"without_party_totals": True},
        OPTIONS | {"groupby": _GROUPBY, "without_party_totals": True},
    ],
    ids=["plain", "groupby"],
)
async def test_a_root_minted_without_party_totals_is_minted_with_the_option_again(
    scene: Scene, recorded: dict[str, Any]
) -> None:
    """The option is apis', sent as recorded and stated again in the replayed recipe,
    whose normal form stays."""
    original, recipe = await scene.fixed(recorded)
    scene.dataset.move(SECOND_VALUES)

    replayed = await scene.replay(recipe)

    assert isinstance(replayed, Replayed), replayed
    (minted,) = scene.dataset.minted
    assert minted.options == recorded
    (root,) = replayed.recipe["roots"]
    assert (
        root["frame"]
        == frame_ref_for(
            spec_id=SPEC,
            content_version=SECOND,
            groupby=recorded.get("groupby"),
            without_party_totals=True,
        ).model_dump()
    )
    assert root["options"] == recorded
    assert replayed.normal_form_changed is False
    assert replayed.recipe["normal_form_hash"] == recipe["normal_form_hash"]
    assert replayed.frame != original


async def test_a_replay_of_unmoved_data_names_the_frame_already_computed(scene: Scene) -> None:
    original, recipe = await scene.fixed()

    replayed = await scene.replay(recipe)

    assert isinstance(replayed, Replayed)
    assert replayed.frame == original
    assert replayed.recipe == recipe


async def test_a_root_with_a_member_this_build_does_not_know_is_replayed(scene: Scene) -> None:
    """A recipe stored by a build whose mint record carries a later member replays:
    the roots are read as `read_mint_record` reads a stored record."""
    original, recipe = await scene.fixed()
    recipe = {**recipe, "roots": [{**root, "a_later_member": "x"} for root in recipe["roots"]]}

    replayed = await scene.replay(recipe)

    assert isinstance(replayed, Replayed)
    assert replayed.frame == original


async def test_a_replay_past_its_deadline_is_pending_and_the_next_call_finishes(
    scene: Scene,
) -> None:
    _, recipe = await scene.fixed()
    scene.dataset.move(SECOND_VALUES)
    clock = Clock()

    def run_out(name: str) -> None:
        clock.now = 100.0

    scene.tools.after = run_out
    stopped = await scene.replay(recipe, deadline=CallDeadline(expires_at=50.0, clock=clock))

    assert stopped == Pending(retry_after_s=1.0, reason="deadline")
    assert scene.tools.names == ["filter"]

    scene.tools.after = None
    resumed = await scene.replay(recipe, deadline=CallDeadline(expires_at=500.0, clock=clock))

    assert isinstance(resumed, Replayed)


async def test_a_queued_root_mint_is_pending_and_no_verb_runs(scene: Scene) -> None:
    _, recipe = await scene.fixed()
    scene.dataset.move(SECOND_VALUES)
    scene.dataset.answers = [
        QueuedOperation(operation_id="op_" + "0" * 64, status="pending", retry_after_s=1.5)
    ]

    queued = await scene.replay(recipe)
    done = await scene.replay(recipe)

    assert queued == Pending(retry_after_s=1.5, reason="mint_queued")
    assert isinstance(done, Replayed)
    # Both calls sent the recorded mint, and the verbs ran once, on the second.
    assert scene.dataset.minted == [MintRecord.model_validate(recipe["roots"][0])] * 2
    assert scene.tools.names == ["filter", "growth"]


async def test_a_verbs_refusal_on_current_data_is_returned_under_its_code(scene: Scene) -> None:
    _, recipe = await scene.fixed()
    # No reporter holds 2019 any more, so the recorded window has no start.
    scene.dataset.move({reporter: yearly(range(2020, 2024), start=1.0) for reporter in REPORTERS})

    refused = await scene.replay(recipe)

    assert isinstance(refused, Refused)
    assert (refused.code, refused.stage) == ("growth_gap_year", "verb")
    assert scene.tools.names == ["filter", "growth"]


async def test_a_refusal_that_names_a_wait_is_pending(scene: Scene) -> None:
    _, recipe = await scene.fixed()
    scene.dataset.move(SECOND_VALUES)
    scene.tools.answers["growth"] = _BUSY

    assert await scene.replay(recipe) == Pending(retry_after_s=4.0, reason="busy")


async def test_a_dataset_joined_beside_a_rolling_step_is_not_read_for_its_period(
    scene: Scene,
) -> None:
    _, recipe = await scene.rolling_beside_fixed()
    scene.dataset.move(SECOND_VALUES)

    replayed = await scene.replay(recipe)

    assert isinstance(replayed, Replayed), replayed
    assert [root["spec_id"] for root in scene.tools.arguments("resolve_anchor")["roots"]] == [SPEC]
    assert scene.tools.names == ["resolve_anchor", "filter", "join"]


async def test_the_anchor_roots_a_recipe_names_are_the_roots_its_period_is_read_over(
    scene: Scene,
) -> None:
    # dfo-apis' runner stores the roots its period was taken over on the top node,
    # here the dataset joined beside the rolling step too.
    _, recipe = await scene.rolling_beside_fixed()
    anchored = copy.deepcopy(recipe)
    anchored["tree"]["anchor_roots"] = [
        {"frame": root["frame"], "root": index} for index, root in enumerate(recipe["roots"])
    ]

    await scene.replay(anchored)

    read = [root["spec_id"] for root in scene.tools.arguments("resolve_anchor")["roots"]]
    assert sorted(read) == sorted([SPEC, _BESIDE])


@pytest.mark.parametrize(
    ("held", "options", "version_count", "expected"),
    [
        ("recorded", OPTIONS, None, ("root_rendering_ambiguous", "mint")),
        ("unheld", OPTIONS, 1, ("root_rendering_ambiguous", "mint")),
        ("unheld", OPTIONS, 2, "replayed"),
        ("unheld", OPTIONS | {"groupby": _GROUPBY}, 2, "replayed"),
        ("unheld", OPTIONS | {"groupby": _GROUPBY}, None, ("root_rendering_ambiguous", "mint")),
        ("unheld", OPTIONS, None, "replayed"),
        ("undecodable", OPTIONS, None, ("stored_frame_unusable", "mint")),
        ("unavailable", OPTIONS, None, "busy"),
    ],
    ids=[
        "recorded-one",
        "no-record-version-of-one",
        "no-record-version-of-several",
        "groupby-on-its-versions-pair-version-of-several",
        "groupby-on-its-versions-pair-uncounted",
        "default-options-uncounted",
        "undecodable",
        "store-unavailable",
    ],
)
async def test_a_root_recorded_with_one_stat_var_that_now_holds_two_is_refused(
    scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
    held: str,
    options: dict[str, Any],
    version_count: int | None,
    expected: Any,
) -> None:
    """The runner's recipe root carries no StatVar count, so the count is the one
    the mint record under the root's pair holds, else the one dfo-apis states for the
    recorded dataset version. A count of one is ambiguous. No count from either is
    ambiguous for a groupby root held under its version's own pair, which a sum and
    an unsummed read could share, and a root of default options, which names its
    rendering, replays without one. A record that does not decode refuses, and a
    store that may answer when asked again waits."""
    scene.dataset.names_groupby = False
    _, recipe = await scene.fixed(options)
    scene.dataset.names_groupby = True
    if "groupby" in options:
        # The runner names a groupby root's frame for its groupby, so a root held
        # under its version's own pair is one data-mcp registered before it named a
        # groupby, published with its whole mint record but the count.
        recipe = scene.published_from_the_store(recipe)
        del recipe["roots"][0]["stat_var_count"]
    assert recipe["roots"][0]["frame"] == recipe["roots"][0]["dataset"]
    assert "stat_var_count" not in recipe["roots"][0]
    scene.dataset.serve(
        Frame.build(
            role_keys=["reporter"],
            rows=reporter_rows(SECOND_VALUES) + reporter_rows(SECOND_VALUES, stat_var="dcid:Other"),
        )
    )
    stored = scene.store.get_mint_record
    root = FrameRef.model_validate(recipe["roots"][0]["frame"])

    async def answered(ref: FrameRef) -> MintRecord | None:
        if ref != root or held == "recorded":
            return await stored(ref)
        if held == "undecodable":
            raise FrameIntegrityError(ref, reason="stored mint record does not decode")
        if held == "unavailable":
            raise StoreUnavailable(ref, reason="ServiceUnavailable: 503")
        return None

    monkeypatch.setattr(scene.store, "get_mint_record", answered)
    if version_count is not None:
        dataset = recipe["roots"][0]["dataset"]
        scene.apis.stat_var_counts[(dataset["spec_id"], dataset["content_version"])] = version_count
    # A root past the mint stage reaches the verb, which answers busy.
    scene.tools.answers["filter"] = _BUSY

    outcome = await scene.replay(recipe)

    if expected == "replayed":
        assert isinstance(outcome, Pending), outcome
        assert scene.tools.names == ["filter"]
        return
    if expected == "busy":
        assert outcome == Pending(retry_after_s=BUSY_RETRY_AFTER_S, reason="busy")
    else:
        assert isinstance(outcome, Refused)
        assert (outcome.code, outcome.stage) == expected
    assert scene.tools.calls == []


@pytest.mark.parametrize("fault", ["undecodable", "unavailable"])
async def test_a_root_that_still_holds_one_stat_var_replays_without_reading_its_count(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """A new mint of one StatVar names one frame for both renderings, so the
    recorded count does not matter and is not read: a store that cannot answer for
    the root's pair leaves the replay alone."""
    _, recipe = await scene.fixed()
    scene.dataset.move(SECOND_VALUES)
    stored = scene.store.get_mint_record
    root = FrameRef.model_validate(recipe["roots"][0]["frame"])
    reads: list[FrameRef] = []

    async def failing(ref: FrameRef) -> MintRecord | None:
        if ref != root:
            return await stored(ref)
        reads.append(ref)
        if fault == "undecodable":
            raise FrameIntegrityError(ref, reason="stored mint record does not decode")
        raise StoreUnavailable(ref, reason="TooManyRequests: 429")

    monkeypatch.setattr(scene.store, "get_mint_record", failing)

    replayed = await scene.replay(recipe)

    assert isinstance(replayed, Replayed), replayed
    assert reads == []


@pytest.mark.parametrize(
    ("columns", "edit"),
    [
        (["party_kind"], "as-stored"),
        (["party_kind"], "stamp-dropped"),
        ([], "digest-dropped"),
        (["kind"], "kind-rewritten"),
    ],
    ids=["as-stored", "stamp-dropped", "digest-dropped", "kind-rewritten"],
)
async def test_a_groupby_sum_held_under_a_pair_of_its_own_is_recognised_as_the_sum(
    scene: Scene, columns: list[str], edit: str
) -> None:
    """A groupby root's pair was named from the options it was minted with, so a
    pair apart from its version's holds the sum, whatever the record keeps of the
    stamp or the file digest. dfo-apis' `normalise-recipes` rewrites a root that
    asked for the retired `kind` token to ask for the party kind, class and whole
    columns, and keeps its frame, stamp and digest: the frame was named from the old
    options, so naming it again from the new ones would read the sum as unsummed
    once a second StatVar contributes."""
    scene.dataset.enrichment_stamp = "stamp-a"
    options = OPTIONS | {"groupby": _GROUPBY}
    if columns:
        options |= {"columns": columns}
    _, stored = await scene.fixed(options)
    recipe = scene.published_from_the_store(stored)
    (root,) = recipe["roots"]
    if edit == "stamp-dropped":
        del root["enrichment_stamp"]
    elif edit == "digest-dropped":
        root["frame"] = frame_ref_for(
            spec_id=root["dataset"]["spec_id"],
            content_version=root["dataset"]["content_version"],
            groupby=_GROUPBY,
            artifact_digest="sha256:" + "d" * 64,
        ).model_dump()
    elif edit == "kind-rewritten":
        root["options"] = root["options"] | {"columns": sorted(KIND_COLUMNS)}
    assert root["frame"] != root["dataset"]
    scene.dataset.serve(
        Frame.build(
            role_keys=["reporter"],
            rows=reporter_rows(SECOND_VALUES) + reporter_rows(SECOND_VALUES, stat_var="dcid:Other"),
        )
    )
    # A root past the mint stage reaches the verb, which answers busy.
    scene.tools.answers["filter"] = _BUSY

    outcome = await scene.replay(recipe)

    assert isinstance(outcome, Pending), outcome
    if edit == "kind-rewritten":
        # The replay mints the rewritten options as they are.
        assert scene.dataset.minted[-1].options["columns"] == sorted(KIND_COLUMNS)


@pytest.mark.parametrize(
    ("recorded_base", "names_groupby", "ambiguous"),
    [(None, False, True), ("cv_" + "9" * 32, False, False), (None, True, False)],
    ids=[
        "recorded-under-a-raw-version",
        "recorded-as-a-collapse",
        "recorded-under-the-pair-naming-its-groupby",
    ],
)
async def test_a_summed_root_that_comes_back_as_a_collapse_is_refused_unless_recorded_as_one(
    scene: Scene, recorded_base: str | None, names_groupby: bool, ambiguous: bool
) -> None:
    """A sum registered under its raw version's own pair shared it with the unsummed
    frame, so its record cannot say which it was. One registered under the pair
    naming its groupby was the sum, whatever version it comes back under."""
    scene.dataset.names_groupby = names_groupby
    _, stored = await scene.fixed(OPTIONS | {"groupby": _GROUPBY})
    recipe = scene.published_from_the_store(stored)
    scene.dataset.move(SECOND_VALUES)
    scene.apis.versions[SPEC] = [
        {
            "content_version": SECOND,
            "base_content_version": "cv_" + "8" * 32,
            "rendering": "groupby",
            "groupby": _GROUPBY,
        },
        {
            "content_version": FIRST,
            "base_content_version": recorded_base,
            "rendering": "plain" if recorded_base is None else "groupby",
            "groupby": None if recorded_base is None else _GROUPBY,
        },
    ]

    outcome = await scene.replay(recipe)

    if ambiguous:
        assert isinstance(outcome, Refused)
        assert (outcome.code, outcome.stage) == ("root_rendering_ambiguous", "mint")
        assert scene.tools.calls == []
    else:
        assert isinstance(outcome, Replayed)


@pytest.mark.parametrize(
    ("recorded", "sorted_when_recorded"),
    [
        (OPTIONS | {"groupby": _GROUPBY, WITHOUT_PARTY_TOTALS: True}, True),
        (OPTIONS | {"groupby": {"by": ["time_period", "reporter"], "op": "sum"}}, False),
    ],
    ids=["flow-breakdown-with-the-cut", "by-unsorted"],
)
async def test_a_sum_under_the_pair_naming_its_groupby_replays_when_it_comes_back_as_a_collapse(
    scene: Scene, recorded: dict[str, Any], sorted_when_recorded: bool
) -> None:
    """The record's pair names its cut, and `by` in the order it was named with, so the
    replay sees the sum and keeps the stored recipe's normal form, whatever versions
    apis lists. The runner stores a root with `by` sorted however the mint named it,
    and the replay mints the root with the options the runner stored."""
    scene.dataset.sorts_by = sorted_when_recorded
    _, recipe = await scene.fixed(recorded)
    scene.dataset.sorts_by = True
    scene.dataset.move(SECOND_VALUES)
    scene.apis.versions[SPEC] = [
        {
            "content_version": SECOND,
            "base_content_version": "cv_" + "8" * 32,
            "rendering": "groupby",
            "groupby": normal_groupby(recorded["groupby"]),
        },
        {"content_version": FIRST, "base_content_version": None, "rendering": "plain"},
    ]

    replayed = await scene.replay(recipe)

    assert isinstance(replayed, Replayed), replayed
    (stored,) = recipe["roots"]
    assert [minted.options for minted in scene.dataset.minted] == [stored["options"]]
    (root,) = replayed.recipe["roots"]
    assert root["options"] == stored["options"]
    assert replayed.recipe["normal_form_hash"] == recipe["normal_form_hash"]
    assert replayed.normal_form_changed is False


async def test_a_replay_whose_normal_form_moved_is_refused(
    scene: Scene,
) -> None:
    _, recipe = await scene.fixed()
    scene.dataset.move(SECOND_VALUES)
    # Another mint reached the new version first, with other options, and the
    # store keeps the first record written under a pair.
    current = FrameRef(spec_id=SPEC, content_version=SECOND)
    await scene.store.put_mint_record(
        MintRecord(frame=current, dataset=current, options=OPTIONS | {"groupby": _GROUPBY})
    )

    refused = await scene.replay(recipe)

    assert isinstance(refused, Refused)
    assert (refused.code, refused.stage) == ("recipe_normal_form_changed", "recipe")


async def test_replacement_populations_go_on_every_rolling_call_and_change_the_normal_form(
    scene: Scene,
) -> None:
    _, recipe = await scene.rolling()
    scene.dataset.move(SECOND_VALUES)
    replacement = [{"spec_id": SPEC, "bindings": {"reporter": ["dcid:USA", "dcid:FRA"]}}]
    canonical = [{"spec_id": SPEC, "bindings": {"reporter": ["dcid:FRA", "dcid:USA"]}}]

    replayed = await scene.replay(recipe, populations=replacement)

    assert isinstance(replayed, Replayed), replayed
    assert replayed.normal_form_changed is True
    assert replayed.recipe["normal_form_hash"] != recipe["normal_form_hash"]
    assert replayed.recipe["anchor"]["period"] == "2023"
    anchor = scene.tools.arguments("resolve_anchor")
    assert anchor == {
        "populations": canonical,
        "roots": [{"spec_id": SPEC, "content_version": SECOND}],
    }
    called = scene.tools.arguments("growth")
    assert called["rolling"]["population"] == canonical
    assert (called["window_start"], called["window_end"]) == ("2020", "2023")
    assert called["anchor_key"].startswith("rak_")


async def test_replacement_populations_for_a_recipe_of_fixed_periods_are_refused(
    scene: Scene,
) -> None:
    _, recipe = await scene.fixed()

    refused = await scene.replay(recipe, populations=[{"spec_id": SPEC, "bindings": {}}])

    assert isinstance(refused, Refused)
    assert (refused.code, refused.stage) == ("populations_not_applicable", "anchor")
    assert scene.tools.calls == []


async def test_rolling_op_specs_that_carry_different_populations_are_refused(
    scene: Scene,
) -> None:
    _, recipe = await scene.rolling()
    disagreeing = copy.deepcopy(recipe)
    inner = copy.deepcopy(disagreeing["tree"])
    inner["frame"] = {"spec_id": "ops_" + "b" * 32, "content_version": "ocv_" + "b" * 32}
    inner["op_spec"]["parameters"]["rolling"]["population"] = [
        {"spec_id": SPEC, "bindings": {"reporter": ["dcid:FRA"]}}
    ]
    disagreeing["tree"]["inputs"]["frame_ref"] = inner

    refused = await scene.replay(disagreeing)

    assert isinstance(refused, Refused)
    assert (refused.code, refused.stage) == ("rolling_populations_differ", "anchor")
    assert scene.tools.calls == []


@pytest.mark.parametrize(
    "recipe",
    [
        {"schema_version": 2, "tree": {"op_spec": {}}, "roots": []},
        {"schema_version": 1, "tree": {"frame": {}, "root": 0}, "roots": []},
        {"schema_version": 1, "tree": {"op_spec": {}}, "roots": [{"frame": "nope"}]},
        {
            "schema_version": 1,
            "tree": {"op_spec": {}},
            "roots": [
                {
                    "frame": {"spec_id": SPEC, "content_version": FIRST},
                    "dataset": {"spec_id": SPEC, "content_version": FIRST},
                    "options": OPTIONS | {"groupby": {"by": [1, "reporter"], "op": "sum"}},
                }
            ],
        },
    ],
    ids=[
        "another-schema-version",
        "a-root-frame",
        "a-root-that-is-no-mint-record",
        "a-root-whose-groupby-names-no-axes",
    ],
)
async def test_a_recipe_this_build_cannot_read_is_refused(
    scene: Scene, recipe: dict[str, Any]
) -> None:
    refused = await scene.replay(recipe)

    assert isinstance(refused, Refused)
    assert (refused.code, refused.stage) == ("recipe_invalid", "recipe")
    assert scene.dataset.minted == []


def test_the_replayer_imports_no_model_planner_or_session_code() -> None:
    """A refresh has no conversation: the module loads none of the planner, the
    compiler, the executor, the model runtime, or the rest of the harness package."""
    probe = (
        "import sys, harness.recipe_replay\n"
        "roots = ('planner', 'compiler', 'executor', 'translator', 'orchestrator', "
        "'pydantic_ai', 'google.genai', 'sqlalchemy', 'asyncpg')\n"
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] == 'harness' "
        "or any(m == r or m.startswith(r + '.') for r in roots))\n"
        "print(loaded)"
    )

    ran = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)

    assert ran.stdout.strip() == "['harness', 'harness.recipe_replay']"
