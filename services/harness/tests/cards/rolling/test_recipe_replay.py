"""`harness.cards.rolling.recipe_replay`: a stored recipe computed again on newer data.

The verbs are analysis-mcp's registered tools (`analysis_mcp.runner.verbs`), computing on
dfo-apis' analysis runner replayed from its recorded answers (`conftest.runner`),
behind a double that counts each call. The mint is `Dataset`, which registers a
dataset's current frame as data-mcp's mint does, under the version its canonical
frame names, so two tests holding different rows never send one request. apis is
`FakeApis` behind `httpx2.MockTransport`, which reads the recipe of each frame the
runner stored from it. The real services and data-mcp's real mint are in
`test_recipe_replay_integration.py`.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import subprocess
import sys
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any

import pytest
from common.materialisation.frame_name import WITHOUT_PARTY_TOTALS
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.service.call_limit import CallDeadline
from common.service.caller import (
    conversation_caller,
    current_caller,
    current_turn,
    set_supplied_caller,
    set_supplied_turn,
)
from data_mcp.upstream.operations import QueuedOperation
from dfo_frame_grammar import Frame
from fastmcp.tools import ToolResult
from harness.cards.rolling.recipe_replay import Pending, Refused, Replayed
from harness.pipeline.surface.context import (
    current_caller_turn,
    current_conversation_id,
    current_turn_id,
    shared_work_context,
)
from harness.pipeline.surface.parent import CallerTurn
from opentelemetry import trace
from testkit.clock import FakeClock

from ...support.cards.recipe_replay import (
    BESIDE,
    Scene,
    Wire,
    shared_wire,
    wire_identity,
)
from ...support.replay_support import (
    FIRST,
    FIRST_VALUES,
    OPTIONS,
    REPORTERS,
    SECOND,
    SECOND_VALUES,
    SPEC,
    reporter_rows,
    yearly,
)


@pytest.fixture
async def store() -> AsyncIterator[InMemoryMaterialisationStore]:
    held = InMemoryMaterialisationStore()
    set_store(held)
    yield held
    set_store(None)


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
    # The replay names the version it read its root at.
    assert replayed.roots == (FrameRef(spec_id=SPEC, content_version=SECOND),)
    # 2019 to 2022 is 100 to 130 in the first version and 150 to 180 in the second.
    assert await scene.growth_of(original) == pytest.approx({"dcid:FRA": 0.3, "dcid:GBR": 0.15})
    assert await scene.growth_of(replayed.frame) == pytest.approx(
        {"dcid:FRA": 0.2, "dcid:GBR": 0.1}
    )
    # The root is minted as recorded, and a tree of fixed periods resolves no anchor.
    assert scene.dataset.minted == [MintRecord.model_validate(recipe["roots"][0])]
    assert scene.tools.names == ["filter", "growth"]


@pytest.mark.parametrize("surface", ["studio", "website"])
async def test_a_replays_verbs_name_no_caller_or_turn_of_the_request_that_started_it(
    scene: Scene, surface: str
) -> None:
    """A replay runs in the work its callers join (`RollingCards`, `LiveRefresh`), so the
    verbs it calls carry no caller or turn, supplied or from the conversation the
    harness's child calls read. They name the surface the replay serves to the child
    servers and to dfo-apis, `website` for a share the website refreshes, and nothing to
    a door that names the caller. Each node's task belongs to that work, so its verbs
    record under the span the work opened."""
    _, recipe = await scene.fixed()
    scene.dataset.move(SECOND_VALUES)
    seen: list[tuple[str, str | None, str | None, CallerTurn, Wire]] = []
    traces: list[int] = []

    def after(name: str) -> None:
        seen.append(
            (name, current_caller(), current_turn(), current_caller_turn(), wire_identity())
        )
        traces.append(trace.get_current_span().get_span_context().trace_id)

    scene.tools.after = after
    set_supplied_caller(conversation_caller("user-1/conv-a"))
    set_supplied_turn("tr_" + "1" * 16)
    current_conversation_id.set("user-1/conv-a")
    current_turn_id.set("tr_" + "1" * 16)
    assert current_caller_turn().caller is not None  # the control: the request names it

    async def shared() -> tuple[Any, int]:
        with trace.get_tracer(__name__).start_as_current_span("work") as work:
            replayed = await scene.replay(recipe, surface=surface)
        return replayed, work.get_span_context().trace_id

    replayed, work = await asyncio.create_task(
        shared(), context=shared_work_context(surface=surface)
    )

    assert isinstance(replayed, Replayed), replayed
    assert seen == [
        ("filter", None, None, CallerTurn(None, None, surface), shared_wire(surface)),
        ("growth", None, None, CallerTurn(None, None, surface), shared_wire(surface)),
    ]
    assert traces == [work, work]


async def test_a_replay_inside_shared_work_of_another_surface_is_refused(
    scene: Scene,
) -> None:
    """A replay's verbs run in the work its callers join, so a replay for one surface
    inside work for another raises before any root is minted or verb called: its
    calls would be logged under a surface it does not serve."""
    _, recipe = await scene.fixed()
    scene.dataset.move(SECOND_VALUES)
    minted_before = list(scene.dataset.minted)

    with pytest.raises(ValueError, match="website"):
        await asyncio.create_task(
            scene.replay(recipe, surface="website"),
            context=shared_work_context(surface="studio"),
        )

    assert scene.dataset.minted == minted_before
    assert "filter" not in scene.tools.names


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
    # The mint request is the recorded record as it stands: its options, with
    # `without_party_totals` and the groupby, reach the mint unchanged.
    assert scene.dataset.minted == [MintRecord.model_validate(recipe["roots"][0])]
    (root,) = replayed.recipe["roots"]
    assert root["dataset"] == {"spec_id": SPEC, "content_version": SECOND}
    assert root["options"] == recorded
    assert root["frame"] != recipe["roots"][0]["frame"]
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
    """A recipe published by a build whose mint record carries a later member replays:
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
    clock = FakeClock()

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


async def test_a_rolling_side_its_op_spec_leaves_out_is_read_for_its_period(
    scene: Scene,
) -> None:
    """dfo-apis' runner stores an op-spec without its frame slots, which its node's
    `inputs` fill. The rolling filter on the join's right side is walked all the
    same, so the period is taken over the dataset it reads."""
    scene.dataset.others[BESIDE] = Frame.build(
        role_keys=["reporter"], rows=reporter_rows(FIRST_VALUES, stat_var="dcid:Population")
    )
    kept = await scene.since(await scene.root(), spec_ids=[SPEC])
    beside = await scene.root(spec_id=BESIDE)
    _, recipe = await scene.stored(await scene.joined(beside, kept))
    stored = copy.deepcopy(recipe)
    parameters = stored["tree"]["op_spec"]["parameters"]
    del parameters["right_frame_ref"]
    assert "frame_ref" not in parameters
    assert "right_frame_ref" in stored["tree"]["inputs"]
    scene.dataset.move(SECOND_VALUES)

    replayed = await scene.replay(stored)

    assert isinstance(replayed, Replayed), replayed
    assert [root["spec_id"] for root in scene.tools.arguments("resolve_anchor")["roots"]] == [SPEC]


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
    assert sorted(read) == sorted([SPEC, BESIDE])


def _drop_anchor_roots(node: dict[str, Any]) -> None:
    """The runner names the period's roots on a tree it stores, so the engine's walk
    would never read the malformed op-spec."""
    node.pop("anchor_roots", None)
    for child in node.get("inputs", {}).values():
        _drop_anchor_roots(child)


def _predicate_no_object(tree: dict[str, Any]) -> None:
    tree["inputs"]["frame_ref"]["op_spec"]["parameters"]["predicates"] = ["2021"]


def _rolling_offset_missing(tree: dict[str, Any]) -> None:
    for predicate in tree["inputs"]["frame_ref"]["op_spec"]["parameters"]["predicates"]:
        predicate["rolling"].pop("offset")


def _rolling_offset_a_string(tree: dict[str, Any]) -> None:
    for predicate in tree["inputs"]["frame_ref"]["op_spec"]["parameters"]["predicates"]:
        predicate["rolling"]["offset"] = "-1"


def _category_match_without_column(tree: dict[str, Any]) -> None:
    tree["inputs"]["frame_ref"]["op_spec"]["parameters"]["predicates"] = [
        {"kind": "category_match", "values": ["x"]}
    ]


def _entity_binding_no_mapping(tree: dict[str, Any]) -> None:
    tree["op_spec"]["parameters"]["left_entity"] = "reporter"


def _on_under_a_verb_without_sides(tree: dict[str, Any]) -> None:
    tree["op_spec"]["verb"] = "join"
    tree["op_spec"]["parameters"]["on"] = {"reporter": "reporter"}


def _on_a_string(tree: dict[str, Any]) -> None:
    tree["op_spec"]["verb"] = "sum_of"
    tree["op_spec"]["parameters"]["on"] = "reporter"


@pytest.mark.parametrize(
    ("break_tree", "anchored", "fault"),
    [
        (_predicate_no_object, False, False),
        (_predicate_no_object, True, False),
        (_rolling_offset_missing, False, False),
        (_rolling_offset_missing, True, False),
        (_rolling_offset_a_string, False, False),
        (_rolling_offset_a_string, True, False),
        (_category_match_without_column, False, True),
        (_entity_binding_no_mapping, False, True),
        (_on_under_a_verb_without_sides, False, True),
        (_on_a_string, False, True),
    ],
    ids=[
        "predicate-walked",
        "predicate-anchor-roots",
        "offset-missing-walked",
        "offset-missing",
        "offset-string-walked",
        "offset-string",
        "no-column",
        "entity-no-mapping",
        "on-join",
        "sum-of-on-a-string",
    ],
)
async def test_a_stored_tree_the_engine_cannot_walk_is_refused_at_the_anchor(
    scene: Scene,
    caplog: pytest.LogCaptureFixture,
    break_tree: Callable[[dict[str, Any]], None],
    anchored: bool,
    fault: bool,
) -> None:
    """A predicate that is no object or a rolling reference without an integer offset
    is refused whichever way the period's roots are found; any other exception the
    engine's walk of the tree (`dfo_analysis_engine.spec.rolling.rolling_roots`) raises
    is refused too, logged at error as an engine fault or unreadable stored tree.
    `op_spec_invalid` comes before any tool is called."""
    _, recipe = await scene.rolling_beside_fixed()
    broken = copy.deepcopy(recipe)
    break_tree(broken["tree"])
    _drop_anchor_roots(broken["tree"])
    if anchored:
        broken["tree"]["anchor_roots"] = [
            {"frame": root["frame"], "root": index} for index, root in enumerate(recipe["roots"])
        ]

    with caplog.at_level(logging.ERROR, logger="harness.cards.rolling.recipe_replay"):
        refused = await scene.replay(broken)

    assert isinstance(refused, Refused), refused
    assert (refused.code, refused.stage) == ("op_spec_invalid", "anchor")
    assert scene.tools.calls == []
    errors = [r for r in caplog.records if r.name == "harness.cards.rolling.recipe_replay"]
    assert [r.exc_info is not None for r in errors] == ([True] if fault else [])


@pytest.mark.parametrize(
    ("version", "frozen", "code"),
    [
        (1, False, "recipe_not_migrated"),
        (None, False, "recipe_not_migrated"),
        (1, True, "recipe_frozen"),
        (2, False, None),
        (2, True, None),
        (3, False, "recipe_invalid"),
    ],
    ids=["unmigrated", "unversioned", "frozen", "canonical", "canonical-marked", "unknown"],
)
async def test_a_recipe_replays_only_in_the_canonical_form_the_migration_writes(
    scene: Scene, version: int | None, frozen: bool, code: str | None
) -> None:
    """dfo-apis writes `schema_version` 2 on a recipe its write path or its migration
    sweep made canonical. A stored row below it, versioned 1 or not at all, waits on
    the migration, unless its owner accepted it as one the migration cannot settle
    (the `frozen` member), which no retry clears. Any other version is no recipe this
    build reads. All three refuse before any mint, and a canonical recipe replays
    whatever else its body holds."""
    _, recipe = await scene.fixed()
    stored = {key: value for key, value in recipe.items() if key != "schema_version"}
    if version is not None:
        stored["schema_version"] = version
    if frozen:
        stored["frozen"] = "root_not_read"
    scene.dataset.minted.clear()

    outcome = await scene.replay(stored)

    if code is None:
        assert isinstance(outcome, Replayed), outcome
        return
    assert isinstance(outcome, Refused)
    assert (outcome.code, outcome.stage) == (code, "recipe")
    assert scene.dataset.minted == []


@pytest.mark.parametrize(
    ("marks", "expected"),
    [
        ((True, False), "ambiguous"),
        (("true", False), "ambiguous"),
        ((1, False), "ambiguous"),
        ((False, False), "replays"),
    ],
    ids=["one-marked-true", "marked-the-string-true", "marked-1", "all-false"],
)
async def test_a_recipe_with_a_root_marked_shared_never_replays(
    scene: Scene, marks: tuple[object, object], expected: str
) -> None:
    """A root dfo-apis' recipe migration marked `rendering_shared` true may have been
    the sum or the unsummed read, and a replay could only restate its recorded
    options, so the recipe refuses before any mint and its card keeps its last frame.
    Copies all marked false replay, and so does the recipe the runner stores for the
    replay."""
    _, recipe = await scene.rolling_beside_fixed()
    published = scene.published_from_the_store(recipe)
    published["roots"] = [
        root | {"rendering_shared": mark}
        for root, mark in zip(published["roots"], marks, strict=True)
    ]
    scene.dataset.move(SECOND_VALUES)
    scene.dataset.minted.clear()

    outcome = await scene.replay(published)

    if expected == "replays":
        assert isinstance(outcome, Replayed), outcome
        assert isinstance(await scene.replay(outcome.recipe), Replayed)
        return
    assert isinstance(outcome, Refused)
    assert (outcome.code, outcome.stage) == ("root_rendering_ambiguous", "recipe")
    assert scene.dataset.minted == []
    assert scene.tools.calls == []


@pytest.mark.parametrize(
    ("recorded", "sorted_when_recorded"),
    [
        (OPTIONS | {"groupby": _GROUPBY, WITHOUT_PARTY_TOTALS: True}, True),
        (OPTIONS | {"groupby": {"by": ["time_period", "reporter"], "op": "sum"}}, False),
    ],
    ids=["flow-breakdown-with-the-cut", "by-unsorted"],
)
async def test_a_sum_replays_with_the_options_the_runner_stored_after_its_dataset_moves(
    scene: Scene, recorded: dict[str, Any], sorted_when_recorded: bool
) -> None:
    """The runner stores a root with `by` sorted however the mint named it, and the
    replay mints the root with the options the runner stored, so it keeps the stored
    recipe's normal form."""
    scene.dataset.sorts_by = sorted_when_recorded
    _, recipe = await scene.fixed(recorded)
    scene.dataset.sorts_by = True
    scene.dataset.move(SECOND_VALUES)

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
    elsewhere = {"spec_id": BESIDE, "content_version": FIRST}
    anchored["roots"].append({**root, "dataset": elsewhere, "frame": elsewhere})
    anchored["tree"]["anchor_roots"] = [
        {"frame": entry["frame"], "root": index} for index, entry in enumerate(anchored["roots"])
    ]
    minted: list[str] = []

    async def mint(record: MintRecord, *, deadline: CallDeadline) -> Any:
        minted.append(record.dataset.spec_id)
        if record.dataset.spec_id == BESIDE:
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
        assert minted == [SPEC, BESIDE]


@pytest.mark.parametrize("where", ["tree", "anchor-roots"])
async def test_a_recipe_naming_a_root_index_its_roots_do_not_hold_is_refused(
    scene: Scene, where: str
) -> None:
    _, recipe = await scene.rolling()
    broken = copy.deepcopy(recipe)
    if where == "tree":
        broken["tree"]["inputs"]["frame_ref"] = {"root": 1}
    else:
        broken["tree"]["anchor_roots"] = [{"frame": recipe["roots"][0]["frame"], "root": 1}]
    scene.dataset.minted.clear()

    refused = await scene.replay(broken)

    assert isinstance(refused, Refused)
    assert (refused.code, refused.stage) == ("recipe_invalid", "recipe")
    assert scene.dataset.minted == []


@pytest.mark.parametrize(
    "verb", ["get_data", None, ["aggregate"]], ids=["a-data-tool", "no-verb", "unhashable"]
)
async def test_a_recipe_naming_an_op_that_is_no_verb_is_refused_before_any_call(
    scene: Scene, verb: object
) -> None:
    """Replay calls a tree's ops by name on a surface that routes by name alone, so a
    tree naming anything but an analysis verb is refused before any mint or call."""
    _, recipe = await scene.fixed()
    broken = copy.deepcopy(recipe)
    broken["tree"]["op_spec"]["verb"] = verb
    scene.dataset.minted.clear()

    refused = await scene.replay(broken)

    assert isinstance(refused, Refused), refused
    assert (refused.code, refused.stage) == ("recipe_invalid", "recipe")
    assert scene.dataset.minted == []
    assert scene.tools.calls == []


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
        {"schema_version": 3, "tree": {"op_spec": {}}, "roots": []},
        {"schema_version": 2, "tree": {"frame": {}, "root": 0}, "roots": []},
        {"schema_version": 2, "tree": {"op_spec": {}}, "roots": [{"frame": "nope"}]},
        {
            "schema_version": 2,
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
        "import sys, harness.cards.rolling.recipe_replay\n"
        "roots = ('pydantic_ai', 'google.genai', 'sqlalchemy', 'asyncpg')\n"
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] == 'harness' "
        "or any(m == r or m.startswith(r + '.') for r in roots))\n"
        "print(loaded)"
    )

    ran = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)

    assert ran.stdout.strip() == (
        "['harness', 'harness.cards', 'harness.cards.rolling', "
        "'harness.cards.rolling.recipe_replay']"
    )
