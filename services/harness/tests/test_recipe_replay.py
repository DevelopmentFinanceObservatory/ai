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
    FrameTooLarge,
    InMemoryMaterialisationStore,
    MaterialisationTrace,
    MintRecord,
    normal_groupby,
    set_store,
)
from compiler.caller_clients import CallerTurn, caller_transport
from data_mcp.frame_materialisation import (
    WITHOUT_PARTY_TOTALS,
    frame_ref_for,
)
from data_mcp.get_data_tool import RootMint
from data_mcp.operations import QueuedOperation
from dfo_frame_grammar import Frame, frame_sha256, mint_content_version
from fastmcp.tools import ToolResult
from harness.conversation import current_caller_turn, current_conversation_id, current_turn_id
from harness.recipe_replay import Pending, Refused, Replayed, replay_recipe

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
    `frame_ref_for` named a groupby. With `sorts_by` off, a groupby mint is recorded with
    `by` in the order the record holds, as data-mcp did before it sorted `by`. A mint with `without_party_totals` names the cut in its pair. With an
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

    def published_from_the_store(
        self, recipe: Mapping[str, Any], *, rendering_shared: bool | None
    ) -> dict[str, Any]:
        """`recipe` as one published from the store before the runner held it: each
        root is the whole mint record the store holds for it, with the StatVar count,
        the enrichment stamp and the file digest the runner's recipes leave out, and
        the `rendering_shared` dfo-apis' recipe migration judged it to be, or none
        for a root the migration has not judged."""
        roots = [
            next(
                held
                for held in self.dataset.records
                if held.dataset.model_dump() == root["dataset"] and held.options == root["options"]
            ).model_dump(mode="json")
            | ({} if rendering_shared is None else {"rendering_shared": rendering_shared})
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


# The roots a replay meets: the runner's own record, and a copy of a store mint
# record with the decision dfo-apis' recipe migration wrote on it, or none.
_RUNNER_ROOT = "runner"
_ROOT_COPIES = {"marked": True, "judged-unshared": False, "unjudged": None}


async def _published(scene: Scene, recipe: dict[str, Any], root: str) -> dict[str, Any]:
    if root == _RUNNER_ROOT:
        return recipe
    return scene.published_from_the_store(recipe, rendering_shared=_ROOT_COPIES[root])


def _two_stat_vars() -> Frame:
    """The dataset's next version, with a second StatVar beside the first."""
    return Frame.build(
        role_keys=["reporter"],
        rows=reporter_rows(SECOND_VALUES) + reporter_rows(SECOND_VALUES, stat_var="dcid:Other"),
    )


@pytest.mark.parametrize(
    ("root", "moved_to", "expected"),
    [
        ("marked", "two-stat-vars", "ambiguous"),
        ("marked", "one-stat-var", "replays"),
        ("marked", "unmoved", "replays"),
        ("judged-unshared", "two-stat-vars", "replays"),
        (_RUNNER_ROOT, "two-stat-vars", "replays"),
        ("unjudged", "unmoved", "not-migrated"),
    ],
    ids=[
        "marked-two",
        "marked-one",
        "marked-unmoved",
        "judged-unshared-two",
        "runner-two",
        "unjudged",
    ],
)
async def test_a_marked_root_that_moved_to_several_stat_vars_is_refused(
    scene: Scene, root: str, moved_to: str, expected: str
) -> None:
    """A root marked `rendering_shared` may have been the sum or the unsummed read,
    which were one frame while one StatVar contributed. Once its dataset moves to a
    version of several StatVars the two differ, and the replay refuses it. A marked
    root that did not move, or moved to one StatVar, replays, and so does a copy the
    migration judged unshared and a runner root at any count, which state their
    rendering. A copy the migration has not judged refuses before any mint, since
    its request may be one the mint no longer reads."""
    _, recipe = await scene.fixed()
    recipe = await _published(scene, recipe, root)
    if moved_to == "two-stat-vars":
        scene.dataset.serve(_two_stat_vars())
    elif moved_to == "one-stat-var":
        scene.dataset.move(SECOND_VALUES)
    scene.dataset.minted.clear()
    # A root past the mint stage reaches the verb, which answers busy.
    scene.tools.answers["filter"] = _BUSY

    outcome = await scene.replay(recipe)

    if expected == "replays":
        assert isinstance(outcome, Pending), outcome
        assert scene.tools.names == ["filter"]
        return
    assert isinstance(outcome, Refused)
    assert scene.tools.calls == []
    if expected == "ambiguous":
        assert (outcome.code, outcome.stage) == ("root_rendering_ambiguous", "mint")
    else:
        assert (outcome.code, outcome.stage) == ("recipe_not_migrated", "recipe")
        assert scene.dataset.minted == []


@pytest.mark.parametrize("fault", [FrameIntegrityError, FrameTooLarge])
async def test_a_minted_root_the_store_cannot_serve_is_refused_at_the_mint(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, fault: type[Exception]
) -> None:
    """The mint confirmed a frame the store then holds in a form it cannot serve, so
    the root, and no verb, is what failed."""
    _, recipe = await scene.fixed()
    minted: list[FrameRef] = []

    async def unusable(ref: FrameRef) -> Any:
        minted.append(ref)
        raise fault(ref, reason="unreadable")

    monkeypatch.setattr(scene.store, "open", unusable)

    outcome = await scene.replay(recipe)

    assert isinstance(outcome, Refused)
    assert (outcome.code, outcome.stage) == ("stored_frame_unusable", "mint")
    assert minted
    assert scene.tools.calls == []


@pytest.mark.parametrize(
    ("root", "moved_to", "recorded_base", "ambiguous"),
    [
        ("marked", "collapse", None, True),
        ("marked", "collapse", "cv_" + "9" * 32, False),
        ("marked", "raw-two-stat-vars", None, True),
        (_RUNNER_ROOT, "collapse", None, False),
    ],
    ids=["marked-raw-version", "marked-collapse", "marked-to-raw-two", "runner"],
)
async def test_a_marked_sum_that_comes_back_as_a_collapse_is_refused_unless_recorded_as_one(
    scene: Scene, root: str, moved_to: str, recorded_base: str | None, ambiguous: bool
) -> None:
    """A marked groupby root recorded under a raw version shared its pair with the
    unsummed read, so once it comes back as a collapse of its own the record cannot
    say which it was, and nor once it comes back as a raw version of several
    StatVars. One recorded under a collapse was the sum, and a runner root states
    its rendering in `options`."""
    _, recipe = await scene.fixed(OPTIONS | {"groupby": _GROUPBY})
    recipe = await _published(scene, recipe, root)
    if moved_to == "collapse":
        scene.dataset.move(SECOND_VALUES)
    else:
        scene.dataset.serve(_two_stat_vars())
    scene.apis.versions[SPEC] = [
        {
            "content_version": scene.dataset.content_version,
            "base_content_version": "cv_" + "8" * 32 if moved_to == "collapse" else None,
            "rendering": "groupby" if moved_to == "collapse" else "plain",
            "groupby": _GROUPBY if moved_to == "collapse" else None,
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
        assert isinstance(outcome, Replayed), outcome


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


@pytest.mark.parametrize("replaced", [False, True], ids=["stored-anchor", "replacement"])
async def test_replacement_populations_mint_only_the_roots_the_tree_reads(
    scene: Scene, replaced: bool
) -> None:
    """A stored anchor may name a root the tree never reads, such as another dataset
    of a plan's shared anchor. The stored anchor's period is taken over it, so a
    replay with the stored populations mints it, and its mint refusal ends the
    replay. Replacement populations take the period over the roots the tree reads,
    so that root is not minted and cannot end the replay."""
    _, recipe = await scene.rolling()
    anchored = copy.deepcopy(recipe)
    (root,) = anchored["roots"]
    elsewhere = {"spec_id": _BESIDE, "content_version": FIRST}
    anchored["roots"].append({**root, "dataset": elsewhere, "frame": elsewhere})
    anchored["tree"]["anchor_roots"] = [
        {"frame": entry["frame"], "root": index} for index, entry in enumerate(anchored["roots"])
    ]
    minted: list[str] = []

    async def mint(record: MintRecord, *, deadline: CallDeadline) -> Any:
        minted.append(record.dataset.spec_id)
        if record.dataset.spec_id == _BESIDE:
            return ToolResult(
                content=[],
                structured_content={"code": "dataset_not_found", "message": "gone"},
            )
        return await scene.dataset(record, deadline=deadline)

    populations = [{"spec_id": SPEC, "bindings": {}}] if replaced else None
    outcome = await scene.replay(anchored, mint_root=mint, populations=populations)

    if replaced:
        assert isinstance(outcome, Replayed), outcome
        assert minted == [SPEC]
    else:
        assert isinstance(outcome, Refused)
        assert (outcome.code, outcome.stage) == ("dataset_not_found", "mint")
        assert minted == [SPEC, _BESIDE]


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
