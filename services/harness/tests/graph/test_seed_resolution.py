"""A seeded turn reads every fact about a seed from Search's own answer for its identity.

The browser hands over a Spec block. `harness.graph`'s `seed` node keeps its
spec_id, identity and operations, resolves the identity again through
data-mcp's `resolve_definition`, and stores Search's answer as a definite
search part the orchestrator's agent fetches or plans from. These tests run
data-mcp in process over a `SearchStub` that answers from recorded Spec
blocks, and the turn on the loop (`tests.support.graph.graph_turns`) over Postgres.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2
import pytest
from data_mcp.definitions.holder import set_store as set_definition_store
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.definitions.memory import InMemoryDefinitionStore
from data_mcp.definitions.protocol import DefinitionStoreUnavailable
from data_mcp.server import mcp as data_mcp
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from dfo_analysis_engine.spec.hashed_fields import revision_content
from fastmcp import Client
from harness.agents.host.events import SeedWritten
from harness.graph.nodes import seed
from harness.graph.seeds import SEED_STEP_TOOL, resolve_seed, take_seeds
from harness.pipeline.execution.ledger import InMemoryRunLedger
from harness.pipeline.translation.discovery.pins import resolved_spec
from harness.plan.search.envelope import source_from_spec_block
from harness.plan.search.groups import wire_groups
from harness.studio.clients.summaries import refusal_outcome
from harness.tools.call import OrchestratorCall
from harness.turn.loop import Outcome
from harness.turn.node import NodeCtx, StopScope, TurnKey
from harness.turn.slots.keys import (
    APPLY_CHOICE_STATE_KEY,
    ORCHESTRATOR_APPLIED_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPECS_KEY,
)
from harness.turn.transcript import Transcript
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import DataMcpDefinitions, GroupsSearchStub, SearchStub
from testkit.harness.scripted import ScriptedSurface
from testkit.harness.scripted_genai import ScriptedGenai, Step, reply, text_part
from testkit.harness.scripted_tools import (
    ask_user_call,
    fetch_call,
    plan_call,
    scripted_orchestrator,
)
from testkit.harness.turn_driver import SegmentRun, TurnDriver, scripted_models

from ..support.graph.graph_turns import agent_read, opening_graph, opening_nodes, visited
from ..support.graph.plan_turns import approve_answer, plan_nodes
from ..support.graph.seed_resolution import (
    KENYA,
    QUESTION,
    RANK,
    seeds,
)

# Each recorded parsed-door answer's own resolve time, in milliseconds
# (`diagnostics.timing_ms.total`).
_RECORDED_MS = {
    name: json.loads(
        (
            Path(__file__).parents[3]
            / "data-mcp"
            / "tests"
            / "fixtures"
            / "definitions"
            / f"{name}.json"
        ).read_text()
    )["diagnostics"]["timing_ms"]["total"]
    for name in (
        "resolve_gdp_per_capita_guatemala",
        "resolve_health_spending_broad",
        "resolve_population_guatemala",
    )
}


def _forged_kenya() -> dict[str, Any]:
    """Kenya's block with every fact the browser could restate changed: the entity's
    label and the sentence name Uganda, the coverage and headline counts differ, and
    an open axis claims it sums. The identity, spec_id and StatVars are Kenya's."""
    forged = copy.deepcopy(KENYA)
    resolved = forged["resolved"]
    resolved["entities"][0]["label"] = "Uganda"
    resolved["rendered_sentence"] = resolved["rendered_sentence"].replace("Kenya", "Uganda")
    resolved["coverage"]["dimensions"] = [{"label": "recipients", "count": 1}]
    resolved["headline"] = {**resolved["headline"], "year": 2019, "observations": 7}
    for slot in resolved["slots"]:
        slot["summable"] = True
    return forged


def _block(name: str) -> dict[str, Any]:
    """A Spec block for a dataset named `name`, whose identity hashes to its spec_id."""
    identity = {"identity_version": "spec1", "seed": name, "requested_window": {"kind": "all"}}
    spec_id = spec_id_for(canonicalize(identity))
    return {
        "spec_id": spec_id,
        "definition": {"schema_version": 1, "spec_id": spec_id, "identity": identity},
        "resolved": {
            "rendered_sentence": f"the reading {name}",
            "stat_vars": {"member_count": 1, "member_count_exact": True, "served_count": 1},
        },
    }


class _Steps:
    """The executor: `record_step` collects each step `seed` records, and any
    tool call fails the test. `recorded` holds every step's tool and id, in
    the order recorded."""

    def __init__(self) -> None:
        self.steps: dict[str, dict[str, Any]] = {}
        self.recorded: list[tuple[str, str]] = []

    def record_step(
        self, *, tool: str, args: dict[str, Any], result: dict[str, Any], step_id: str
    ) -> None:
        del args
        self.steps[step_id] = result
        self.recorded.append((tool, step_id))

    async def __call__(self, *, tool: str, args: dict[str, Any], **_: Any) -> Any:
        raise AssertionError(f"no tool call expected, got {tool}")


@dataclass(frozen=True)
class _Turn:
    """What one turn left: its state as its nodes read it, the turn's spec
    blocks under `ORCHESTRATOR_SPECS_KEY` among it, the steps `seed`
    recorded, the nodes visited in order, and the agent's model."""

    state: dict[str, Any]
    steps: dict[str, dict[str, Any]]
    visited: list[str]
    model: ScriptedGenai

    @property
    def read(self) -> str:
        """The text of the agent's first model request."""
        return agent_read(self.model.requests[0])

    @property
    def parts(self) -> list[dict[str, Any]]:
        """The `parts` the hand-back gave the agent."""
        line = next(line for line in self.read.split("\n") if line.startswith('{"parts"'))
        return json.loads(line)["parts"]


async def _turn(
    engine: AsyncEngine,
    slot: object,
    *,
    executor: _Steps,
    definition_surface: DataMcpDefinitions,
    script: Sequence[Step] = (reply(text_part("done")),),
    on: str = "studio",
) -> tuple[TurnDriver, SegmentRun, _Turn]:
    """Open one turn of `_QUESTION` on the opening nodes with `slot` in the
    seeds slot, as `harness.studio` opens it, resolving seeds through
    `definition_surface`, on the `on` surface, the agent answering from
    `script`; run it to its first pause or its end."""
    models = scripted_models(orchestrator=script)
    nodes = opening_nodes(
        scripted_orchestrator(executor=executor, definition_surface=definition_surface),
        models,
        executor=executor,
        definition_surface=definition_surface,
    )
    driver = TurnDriver(engine, graph=opening_graph(nodes))
    inputs = {} if slot is None else {"seeds": slot}
    run = await driver.turn(QUESTION, inputs=inputs, state={"surface": on})
    state = dict(run.cursor.state)
    if specs := await driver.turns.specs(run.cursor):
        state[ORCHESTRATOR_SPECS_KEY] = specs
    turn = _Turn(state, executor.steps, visited(run.events), models.orchestrator)
    return driver, run, turn


async def _run(
    engine: AsyncEngine, slot: object, surface: DataMcpDefinitions, *, on: str = "studio"
) -> _Turn:
    """Run one turn with `slot` in the seeds slot (`_turn`), its agent
    answering at once."""
    _, _, turn = await _turn(engine, slot, executor=_Steps(), definition_surface=surface, on=on)
    return turn


# The hand-back's opening, ahead of the parts.
_SEEDED = (
    "The user brought these datasets from Search: fetch or plan each with its spec_id. A "
    "part's operations are what the user's question asked of it; ask for them with plan."
)


async def test_a_seeded_turn_hands_the_agent_each_seed_as_a_definite_search_part(
    pg_engine: AsyncEngine,
    definition_store: InMemoryDefinitionStore,
) -> None:
    """Both seeds reach the agent as definite parts with their operations, ahead of
    its first call, and are stored as a search stores its parts, read from `seed`."""
    del definition_store
    water = _block("water")

    turn = await _run(pg_engine, seeds([KENYA, water]), DataMcpDefinitions(served=[KENYA, water]))

    assert turn.visited[:2] == ["seed", "orchestrate"]
    assert _SEEDED in turn.read
    assert [(p["status"], p["spec_id"], p["operations"]) for p in turn.parts] == [
        ("definite", KENYA["spec_id"], [RANK]),
        ("definite", water["spec_id"], [RANK]),
    ]
    assert turn.steps["seeds"]["summary"] == "received 2 of 2 dataset(s) from Search"
    assert set(turn.state[ORCHESTRATOR_SPECS_KEY]) == {KENYA["spec_id"], water["spec_id"]}
    assert [(r["spec_id"], r["origin"]) for r in turn.state[ORCHESTRATOR_SEARCHES_KEY]] == [
        (KENYA["spec_id"], "seed"),
        (water["spec_id"], "seed"),
    ]


# The hand-back's opening on the download surface, which fetches one dataset
# and never plans (`harness.turn.slots.budgets.DOWNLOAD_BUDGETS`).
_SEEDED_ON_DOWNLOAD = (
    "The user brought these datasets from Search: fetch each with its spec_id. A part's "
    "operations are what the user's question asked of it; they cannot run here, so tell the "
    "user the data comes as served. fetch can run once this turn, so fetch the one dataset "
    "the question most needs."
)


async def test_a_seeded_download_turn_hands_back_one_fetch_and_no_plan(
    pg_engine: AsyncEngine,
    definition_store: InMemoryDefinitionStore,
) -> None:
    """On the download surface the hand-back follows the turn's budgets: it offers
    fetch alone, once, for two seeds, and says their operations cannot run."""
    del definition_store
    water = _block("water")

    turn = await _run(
        pg_engine,
        seeds([KENYA, water]),
        DataMcpDefinitions(served=[KENYA, water]),
        on="download",
    )

    assert _SEEDED_ON_DOWNLOAD in turn.read
    assert "plan" not in turn.read.split('{"parts"')[0]
    assert [p["spec_id"] for p in turn.parts] == [KENYA["spec_id"], water["spec_id"]]


async def test_a_turn_with_no_seeds_reaches_the_agent_with_the_question_alone(
    pg_engine: AsyncEngine,
) -> None:
    turn = await _run(pg_engine, None, DataMcpDefinitions())

    assert turn.visited[:2] == ["seed", "orchestrate"]
    assert turn.read.endswith(f"\n{QUESTION}")
    assert turn.steps == {}
    assert ORCHESTRATOR_SEARCHES_KEY not in turn.state


async def test_a_single_reference_seed_spec_fails_its_step_and_the_agent_reads_the_question(
    pg_engine: AsyncEngine,
) -> None:
    reference = {"spec_id": KENYA["spec_id"], "content_version": "cv_" + "0" * 32}

    turn = await _run(pg_engine, reference, DataMcpDefinitions(served=[KENYA]))

    assert turn.steps["seeds"]["refusal"]["code"] == "seed_reference_unused"
    assert turn.visited[:2] == ["seed", "orchestrate"]
    assert turn.read.endswith(f"\n{QUESTION}")


async def test_a_label_the_browser_changed_is_never_read_and_search_names_the_entity(
    pg_engine: AsyncEngine,
    definition_store: InMemoryDefinitionStore,
) -> None:
    """The browser relabels Kenya's identity "Uganda". Search's answer for the identity
    names Kenya, so the stored block and the part the agent reads do, and nothing in
    session state or the agent's request says Uganda."""
    del definition_store
    surface = DataMcpDefinitions(served=[KENYA])

    turn = await _run(pg_engine, seeds([_forged_kenya()]), surface)

    assert turn.steps["seeds"]["outcome"] == "ok"
    stored = turn.state[ORCHESTRATOR_SPECS_KEY][KENYA["spec_id"]]
    assert source_from_spec_block(stored).entities[0].label == "Kenya"
    (part,) = turn.parts
    assert part["resolved"] == KENYA["resolved"]["rendered_sentence"]
    assert "Uganda" not in json.dumps(turn.state)
    assert "Uganda" not in turn.read
    (posted,) = surface.search.posted
    (entry,) = posted["input"]["entries"]
    # The resubmit posts the identity alone; Search derives the population from it.
    assert entry == {
        "entry_kind": "identity",
        "variable_text": KENYA["spec_id"],
        "identity": KENYA["definition"]["identity"],
    }


def _elsewhere() -> dict[str, Any]:
    """Kenya's block under another identity: the same dataset over 2024 alone."""
    identity = {
        **KENYA["definition"]["identity"],
        "requested_window": {"kind": "range", "start_year": 2024, "end_year": 2024},
    }
    spec_id = spec_id_for(canonicalize(identity))
    return {
        **KENYA,
        "spec_id": spec_id,
        "definition": {"schema_version": 1, "spec_id": spec_id, "identity": identity},
    }


_STALE_ANSWERS: dict[str, tuple[dict[str, Any] | None, str]] = {
    "another-spec-id": (
        {"status": "definite", "parts": [{"status": "definite", "spec": _elsewhere()}]},
        f"Search now resolves it to another dataset ({_elsewhere()['spec_id']})",
    ),
    "no-data": (
        {"status": "no_data", "parts": [{"status": "no_data", "no_data": {"reason": "no_series"}}]},
        "Search finds no data for it (no_series)",
    ),
    "no-definition": (
        {
            "status": "definite",
            "parts": [
                {
                    "status": "definite",
                    "spec": {key: value for key, value in KENYA.items() if key != "definition"},
                }
            ],
        },
        "Search's answer for it carries no definition to retrieve",
    ),
    "unreadable": (
        {
            "status": "definite",
            "parts": [{"status": "definite", "spec": {**KENYA, "resolved": "unreadable"}}],
        },
        "Search's answer for it cannot be read (1 errors)",
    ),
    "refused": (
        None,
        "Search no longer resolves it (request_invalid)",
    ),
}


@pytest.mark.parametrize("answer", sorted(_STALE_ANSWERS))
async def test_a_seed_search_no_longer_resolves_as_it_did_is_dropped_with_its_reason(
    pg_engine: AsyncEngine, definition_store: InMemoryDefinitionStore, answer: str
) -> None:
    """Search answers Kenya's identity with another spec_id, with no data, with a block
    that carries no definition, or with a refusal. The seed fails its step and the agent
    is told why it was left out; the other seed reaches it as a definite part."""
    del definition_store
    envelope, reason = _STALE_ANSWERS[answer]
    other = _block("water")
    search = SearchStub(
        [other], answer={KENYA["spec_id"]: envelope} if envelope is not None else None
    )

    turn = await _run(pg_engine, seeds([KENYA, other]), DataMcpDefinitions(search=search))

    refusal = turn.steps["seed-0"]["refusal"]
    assert refusal["code"] == "seed_dropped"
    assert refusal["retry_mode"] == "do_not_retry"
    assert refusal["message"] == f"seed 0 is left out: {reason}. Search for it again to add it."
    assert turn.steps["seeds"]["summary"] == "received 1 of 2 dataset(s) from Search"
    assert [part["spec_id"] for part in turn.parts] == [other["spec_id"]]
    assert (
        f'"dataset 1 from Search" was left out: {reason}. Tell the user, and say that '
        "searching for it again may find it." in turn.read
    )
    assert list(turn.state[ORCHESTRATOR_SPECS_KEY]) == [other["spec_id"]]


class _UnreachableStore:
    """A definition store whose backend cannot be reached."""

    async def put_many(self, definitions: Any) -> None:
        raise DefinitionStoreUnavailable("backend unreachable")

    async def get(self, spec_id: str, *, schema_version: int) -> None:
        raise DefinitionStoreUnavailable("backend unreachable")

    async def aclose(self) -> None:
        pass


async def test_a_seed_data_mcp_cannot_resolve_fails_unavailable_and_the_agent_answers(
    pg_engine: AsyncEngine,
) -> None:
    """The definition store is unreachable, so no seed can be resolved. The seed's
    step and the count fail `service_unavailable`, and the agent is told to answer
    from the question, which it does."""
    set_definition_store(_UnreachableStore())
    try:
        turn = await _run(pg_engine, seeds([KENYA]), DataMcpDefinitions(served=[KENYA]))
    finally:
        set_definition_store(None)

    assert turn.steps["seed-0"]["refusal"]["code"] == "service_unavailable"
    assert turn.steps["seeds"]["refusal"]["code"] == "service_unavailable"
    assert turn.read.endswith(
        f"\n{QUESTION}\n"
        '"dataset 1 from Search" was left out: it could not be read just now. Tell the '
        "user, and say that searching for it again may find it.\n"
        "No dataset from Search can be used, so answer from the question."
    )
    assert ORCHESTRATOR_SEARCHES_KEY not in turn.state
    assert len(turn.model.requests) == 1


async def test_seeds_resolve_together_and_the_turn_waits_for_the_slowest(
    pg_engine: AsyncEngine,
    definition_store: InMemoryDefinitionStore,
) -> None:
    """Each answer is held for a tenth of a recorded resolve's own time. The three
    requests are in flight at once, so the seeds take as long as the slowest answer,
    well short of their sum."""
    del definition_store
    blocks = [_block(name) for name in _RECORDED_MS]
    delay_s = {
        block["spec_id"]: ms / 10_000
        for block, ms in zip(blocks, _RECORDED_MS.values(), strict=True)
    }
    search = SearchStub(blocks, delay_s=delay_s)

    turn = await _run(pg_engine, seeds(blocks), DataMcpDefinitions(search=search))

    assert [part["spec_id"] for part in turn.parts] == [block["spec_id"] for block in blocks]
    assert search.peak == len(blocks)
    added = max(end for _, end in search.spans) - min(start for start, _ in search.spans)
    assert max(delay_s.values()) <= added < 0.7 * sum(delay_s.values())


async def test_a_seed_carries_a_sets_published_total_and_posts_it_to_no_one() -> None:
    # Search recomputes `total` from what the role binds, and a server that
    # predates the field refuses it, so the resubmit posts the set without it.
    fixture = Path(__file__).parents[1] / "fixtures" / "turn" / "search_spec_region_members.json"
    block = json.loads(fixture.read_text())["spec"]
    block["resolved"]["entity_groups"]["observationAbout"]["total"] = "DACAfrica"
    (taken,) = take_seeds([{"spec": block, "operations": []}], record_step=None)
    search = GroupsSearchStub([block])

    part = await resolve_seed(DataMcpDefinitions(InMemoryDefinitionStore(), search=search), taken)

    assert taken.seed.spec.entity_groups is not None
    assert taken.seed.spec.entity_groups["observationAbout"].total == "DACAfrica"
    (posted,) = search.posted
    assert posted["input"]["entries"][0]["entity_groups"] == {
        "observationAbout": {"label": "Africa", "ref": "africa"}
    }
    source = source_from_spec_block(resolved_spec(part, spec_id=block["spec_id"]))
    assert [(group.label, group.total) for group in source.groups] == [("Africa", "DACAfrica")]


@pytest.mark.parametrize(
    ("marked", "hashed"),
    [
        (
            {"whole_of": ["official"]},
            {
                "role": "observationAbout",
                "label": "Africa",
                "ref": "africa",
                "whole_of": ["official"],
            },
        ),
        (
            {"whole_of": ["official"], "side_classes": ["official", "residual"]},
            {
                "role": "observationAbout",
                "label": "Africa",
                "ref": "africa",
                "whole_of": ["official"],
                "side_classes": ["official", "residual"],
            },
        ),
        ({}, {"role": "observationAbout", "label": "Africa", "ref": "africa"}),
        (
            {"whole_of": ["sovereign"], "side_classes": ["official", "residual"]},
            {
                "role": "observationAbout",
                "label": "Africa",
                "ref": "africa",
                "side_classes": ["official", "residual"],
            },
        ),
        (
            {"left_out": [f"residual {n}" for n in range(65)]},
            {"role": "observationAbout", "label": "Africa", "ref": "africa"},
        ),
    ],
    ids=[
        "with-the-marker",
        "with-the-sides-classes",
        "without-the-field",
        "an-unknown-class",
        "past-64-residuals",
    ],
)
async def test_a_seed_resolves_its_set_with_the_classes_its_whole_total_holds(
    monkeypatch: pytest.MonkeyPatch, marked: dict[str, Any], hashed: dict[str, Any]
) -> None:
    # A seed without the field resolves to the group it always did, so a plan hash over
    # the source does not move. One whose field does not parse resolves its set without
    # that field.
    fixture = Path(__file__).parents[1] / "fixtures" / "turn" / "search_spec_region_members.json"
    block = json.loads(fixture.read_text())["spec"]
    block["resolved"]["entity_groups"]["observationAbout"] |= marked
    (taken,) = take_seeds([{"spec": block, "operations": []}], record_step=None)
    resolved: list[Any] = []

    async def capture(surface: object, **kwargs: Any) -> dict[str, Any]:
        resolved.extend(kwargs["groups"])
        return {}

    monkeypatch.setattr("harness.graph.seeds.resolve_definition", capture)

    await resolve_seed(ScriptedSurface(), taken)

    (group,) = resolved
    assert revision_content(group) == hashed


@pytest.mark.parametrize("case", ["dac1", "dac1_non_dac", "dac1_bilateral_uncovered"])
async def test_a_seed_resolves_its_sets_as_the_harness_reads_them_searched(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A recorded block's sets, seeded, post on the seed's resubmit as the same
    block's sets, searched, post on theirs (`harness.plan.search.groups.wire_groups`)."""
    fixture = (
        Path(__file__).parents[1] / "fixtures" / "agents" / "share_whole_dac_donor_wholes.json"
    )
    block = json.loads(fixture.read_text())[case]["whole"]
    (taken,) = take_seeds([{"spec": block, "operations": []}], record_step=None)
    resolved: list[Any] = []

    async def capture(surface: object, **kwargs: Any) -> dict[str, Any]:
        resolved.extend(kwargs["groups"])
        return {}

    monkeypatch.setattr("harness.graph.seeds.resolve_definition", capture)

    await resolve_seed(ScriptedSurface(), taken)

    assert wire_groups(resolved) == wire_groups(source_from_spec_block(block).groups)


async def test_a_seed_over_a_sets_places_keeps_the_set_when_resolved_again() -> None:
    # The browser hands over "African countries" as Search served it; the seed
    # node's resubmit posts Africa beside the identity, so Search's answer, the
    # one the turn reads, names Africa again.
    fixture = Path(__file__).parents[1] / "fixtures" / "turn" / "search_spec_region_members.json"
    block = json.loads(fixture.read_text())["spec"]
    (taken,) = take_seeds([{"spec": block, "operations": []}], record_step=None)
    resolving = DataMcpDefinitions(InMemoryDefinitionStore(), search=GroupsSearchStub([block]))

    part = await resolve_seed(resolving, taken)

    source = source_from_spec_block(resolved_spec(part, spec_id=block["spec_id"]))
    assert [(group.role, group.label, group.ref) for group in source.groups] == [
        ("observationAbout", "Africa", "africa")
    ]


def _forged(block: Mapping[str, Any]) -> dict[str, Any]:
    """`block` with its identity changed, so it does not hash to its spec_id."""
    forged = copy.deepcopy(dict(block))
    forged["definition"]["identity"]["seed"] = "forged"
    return forged


def _misnamed(block: Mapping[str, Any], spec_id: str) -> dict[str, Any]:
    """`block` whose definition names `spec_id`, another block's."""
    misnamed = copy.deepcopy(dict(block))
    misnamed["definition"]["spec_id"] = spec_id
    return misnamed


def _open_role_object(block: Mapping[str, Any]) -> dict[str, Any]:
    """`block` whose identity is a version 2 one opening a role stated as an object,
    which dfo-apis refuses."""
    malformed = copy.deepcopy(dict(block))
    malformed["definition"]["identity"] = {**identity_v2.vector("no-family"), "open_roles": [{}]}
    return malformed


def _undefined(block: Mapping[str, Any]) -> dict[str, Any]:
    """`block` with no definition."""
    return {key: value for key, value in block.items() if key != "definition"}


@pytest.mark.parametrize(
    ("bad", "code"),
    [
        pytest.param(lambda good: _forged(_block("kenya")), "identity_mismatch", id="forged"),
        pytest.param(
            lambda good: _misnamed(_block("kenya"), good["spec_id"]), "seed_invalid", id="misnamed"
        ),
        pytest.param(lambda good: _undefined(_block("kenya")), "seed_invalid", id="undefined"),
        pytest.param(lambda good: _open_role_object(_block("kenya")), "seed_dropped", id="role"),
    ],
)
async def test_a_seed_that_cannot_be_read_fails_its_own_step_and_the_other_reaches_the_agent(
    pg_engine: AsyncEngine, definition_store: InMemoryDefinitionStore, bad: Any, code: str
) -> None:
    """A seed whose identity does not hash to its spec_id, whose definition names
    another spec_id, or that carries no definition fails its own step before
    anything is resolved, and one whose identity Search refuses (an open role
    stated as an object) when Search answers; the seed beside it reaches the agent."""
    good = _block("education")

    turn = await _run(pg_engine, seeds([good, bad(good)]), DataMcpDefinitions(served=[good]))

    assert turn.steps["seed-1"]["refusal"]["code"] == code
    assert turn.steps["seeds"]["summary"] == "received 1 of 2 dataset(s) from Search"
    assert [part["spec_id"] for part in turn.parts] == [good["spec_id"]]
    assert list(turn.state[ORCHESTRATOR_SPECS_KEY]) == [good["spec_id"]]
    assert await definition_store.get(bad(good)["spec_id"], schema_version=1) is None


async def test_a_turn_with_no_seed_it_can_read_reaches_the_agent_with_the_question_alone(
    pg_engine: AsyncEngine,
    definition_store: InMemoryDefinitionStore,
) -> None:
    del definition_store
    turn = await _run(pg_engine, seeds([_undefined(_block("education"))]), DataMcpDefinitions())

    assert turn.steps["seed-0"]["refusal"]["code"] == "seed_invalid"
    assert turn.visited[:2] == ["seed", "orchestrate"]
    assert turn.read.endswith(f"\n{QUESTION}")
    assert ORCHESTRATOR_SEARCHES_KEY not in turn.state


class _RefusesOneSpec(InMemoryDefinitionStore):
    """An in-memory store whose backend cannot take one spec_id's write."""

    def __init__(self, refused: str) -> None:
        super().__init__()
        self._refused = refused

    async def put_many(self, definitions: Any) -> None:
        if any(definition.spec_id == self._refused for definition in definitions):
            raise DefinitionStoreUnavailable("1 of 1 definition write(s) failed")
        await super().put_many(definitions)


async def test_a_seed_the_store_cannot_take_fails_unavailable_and_the_other_reaches_the_agent(
    pg_engine: AsyncEngine,
) -> None:
    education, water = _block("education"), _block("water")
    store = _RefusesOneSpec(education["spec_id"])
    set_definition_store(store)
    try:
        turn = await _run(
            pg_engine, seeds([education, water]), DataMcpDefinitions(served=[education, water])
        )
    finally:
        set_definition_store(None)

    assert turn.steps["seed-0"]["refusal"]["code"] == "service_unavailable"
    assert turn.steps["seeds"]["outcome"] == "ok"
    assert [part["spec_id"] for part in turn.parts] == [water["spec_id"]]
    assert await store.get(education["spec_id"], schema_version=1) is None
    assert await store.get(water["spec_id"], schema_version=1) is not None


@pytest.mark.parametrize("contradicts", [False, True], ids=["a-copy", "another-block"])
async def test_a_seed_naming_an_earlier_seed_s_spec_id_fails_its_own_step_and_the_first_stands(
    pg_engine: AsyncEngine, definition_store: InMemoryDefinitionStore, contradicts: bool
) -> None:
    """One spec_id is one seed: a repeat is refused whether it copies the first
    or carries another `resolved` block and other operations under the same id."""
    del definition_store
    first = _block("education")
    repeat = copy.deepcopy(first)
    operations: Sequence[Mapping[str, Any]] = ()
    if contradicts:
        repeat["resolved"]["rendered_sentence"] = "another reading"
        operations = (RANK,)
    slot = [*seeds([first], operations=()), *seeds([repeat], operations=operations)]

    turn = await _run(pg_engine, slot, DataMcpDefinitions(served=[first]))

    refusal = turn.steps["seed-1"]["refusal"]
    assert refusal["code"] == "seed_duplicate"
    assert refusal["message"] == (
        f"seed 1 names the dataset seed 0 names ({first['spec_id']}); a dataset is handed "
        "over once, and the first stands"
    )
    ((spec_id, operations_read),) = [(p["spec_id"], p["operations"]) for p in turn.parts]
    assert (spec_id, operations_read) == (first["spec_id"], [])


def _refused_mint(request: httpx2.Request) -> httpx2.Response:
    """The apis service's 409 `spec_not_exportable`, answering a `spec_id` mint."""
    assert request.url.path == "/api/datasets"
    return httpx2.Response(
        409,
        json={
            "type": "/codes/spec_not_exportable",
            "title": "Spec Not Exportable",
            "status": 409,
            "detail": "the identity enumerates no member",
            "code": "spec_not_exportable",
            "retryable": False,
        },
    )


class _DataMcpGetData(_Steps):
    """`get_data` through data-mcp in process over its own definition `store`,
    its upstream mint answered by `respond`, read as
    `harness.studio.clients.executor.McpExecutor` reads a refusal."""

    def __init__(
        self, store: InMemoryDefinitionStore, respond: Callable[[httpx2.Request], httpx2.Response]
    ) -> None:
        super().__init__()
        self._store = store
        self._respond = respond

    async def __call__(self, *, tool: str, args: dict[str, Any], **_: Any) -> Any:
        upstream = UpstreamClient(
            settings=DataMcpSettings(), transport=httpx2.MockTransport(self._respond)
        )
        client_holder.set_client(upstream)
        try:
            async with Client(data_mcp) as client:
                # data-mcp's lifespan installs a store of its own on entry.
                set_definition_store(self._store)
                result = await client.call_tool(tool, args, raise_on_error=False)
        finally:
            client_holder.set_client(None)
        assert result.is_error, result
        assert result.structured_content is not None
        return refusal_outcome(result.structured_content)


async def test_a_seed_is_stored_in_the_data_mcp_whose_get_data_retrieves_it(
    definition_store: InMemoryDefinitionStore, pg_engine: AsyncEngine
) -> None:
    """data-mcp holds a definition store apart from the one the harness process
    holds, as when it runs as its own service. The seed is stored in data-mcp's,
    and the agent's `fetch` of it posts its definition to the mint from there."""
    service = InMemoryDefinitionStore()
    block = _block("population")
    posted: list[dict[str, Any]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        posted.append(json.loads(request.content))
        return _refused_mint(request)

    surface = DataMcpDefinitions(service, served=[block])
    await _turn(
        pg_engine,
        seeds([block]),
        executor=_DataMcpGetData(service, respond),
        definition_surface=surface,
        script=[reply(fetch_call(block["spec_id"])), reply(text_part("done"))],
    )

    assert await service.get(block["spec_id"], schema_version=1) is not None
    assert await definition_store.get(block["spec_id"], schema_version=1) is None
    (mint,) = posted
    assert mint["input"]["definition"]["identity"] == block["definition"]["identity"]
    assert [call["spec_id"] for call in surface.calls] == [block["spec_id"]]


async def test_a_seeded_turn_takes_its_seeds_once_across_a_pause(
    definition_store: InMemoryDefinitionStore, pg_engine: AsyncEngine
) -> None:
    """A seeded turn that pauses on `ask_user` resumes without running `seed`
    again: one hand-back and one set of its steps across the turn, which then
    completes. The hand-back follows the user's question in every request,
    the resumed one included."""
    del definition_store
    steps = _Steps()
    driver, paused, turn = await _turn(
        pg_engine,
        seeds([KENYA]),
        executor=steps,
        definition_surface=DataMcpDefinitions(served=[KENYA]),
        script=[
            reply(ask_user_call("Which donors?", "DAC members", "All")),
            reply(text_part("Here are the donors.")),
        ],
    )
    resumed = await driver.answer(
        {"answers": {"q1": {"kind": "option", "spec_id": "o1"}}}, to=paused.pause
    )

    assert "seed" not in visited(resumed.events)
    assert [step for tool, step in steps.recorded if tool == SEED_STEP_TOOL] == ["seeds"]
    model = turn.model
    assert agent_read(model.requests[-1]).count(_SEEDED) == 1
    for request in (model.requests[0], model.requests[-1]):
        texts = ["".join(p.text or "" for p in c.parts or []) for c in request.content_list]
        assert _SEEDED in texts[texts.index(QUESTION) + 1]
    assert resumed.outcome is Outcome.DONE
    assert len(model.requests) == len(model.replies)


class _Describes(_Steps):
    """`_Steps` that answers the `describe_frame` calls an approved plan's run makes."""

    async def __call__(self, *, tool: str, args: dict[str, Any], **_: Any) -> Any:
        assert tool == "describe_frame", tool
        return {"outcome": "ok", "view": {"dimensions": [{"name": "observationAbout"}]}}


async def test_a_seeded_turn_takes_its_seeds_once_across_a_plan_approval(
    definition_store: InMemoryDefinitionStore, pg_engine: AsyncEngine
) -> None:
    """A seeded turn that pauses on a plan's approval resumes without running
    `seed` again: one hand-back and one set of its steps across the turn,
    which then completes. The hand-back follows the user's question in every
    request, the resumed one included."""
    del definition_store
    steps = _Describes()
    surface = DataMcpDefinitions(served=[KENYA])
    models = scripted_models(
        orchestrator=[
            reply(plan_call("rank donors of education aid to Kenya")),
            reply(text_part("Here are the donors.")),
        ]
    )
    nodes = plan_nodes(
        scripted_orchestrator(executor=steps, definition_surface=surface),
        models,
        run_ledger=InMemoryRunLedger(),
        tool_surface=ScriptedSurface(),
        executor=steps,
        definition_surface=surface,
    )
    driver = TurnDriver(pg_engine, graph=opening_graph(nodes))

    paused = await driver.turn(
        QUESTION, inputs={"seeds": seeds([KENYA])}, state={"surface": "studio"}
    )
    card = paused.pause
    assert card.kind == "approve"
    resumed = await driver.answer(approve_answer(card.payload["revision"]), to=card)

    assert "seed" not in visited(resumed.events)
    assert [step for tool, step in steps.recorded if tool == SEED_STEP_TOOL] == ["seeds"]
    model = models.orchestrator
    assert agent_read(model.requests[-1]).count(_SEEDED) == 1
    for request in (model.requests[0], model.requests[-1]):
        texts = ["".join(p.text or "" for p in c.parts or []) for c in request.content_list]
        assert _SEEDED in texts[texts.index(QUESTION) + 1]
    assert resumed.outcome is Outcome.DONE
    assert len(model.requests) == len(model.replies)


async def _chip_seed_written(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], list[Any]]:
    """Run the `seed` node on a chip whose application reassigns the spec
    blocks, sets the applied chip, writes one key back unchanged, and fetches
    through a `fetch` that writes the raw turn state, as the orchestrator's
    `fetch` tool does. Returns the node's state and the events it emitted."""
    kept = {KENYA["spec_id"]: KENYA}
    state: dict[str, Any] = {
        "surface": "studio",
        APPLY_CHOICE_STATE_KEY: {"choice_id": "c", "option_id": "o", "spec_id": "s"},
        ORCHESTRATOR_SPECS_KEY: kept,
        "untouched": {"held": True},
    }

    async def fetch(*, call: OrchestratorCall, **args: Any) -> dict[str, Any]:
        del args
        call.state["fetched"] = {"frames": [{"n": 1}]}
        return {"outcome": "ok"}

    async def apply(ctx: NodeCtx[Any], *, fetch: Any, **_: Any) -> dict[str, str]:
        water = _block("water")
        ctx.state[ORCHESTRATOR_SPECS_KEY] = {**kept, water["spec_id"]: water}
        ctx.state[ORCHESTRATOR_APPLIED_KEY] = {"spec_id": water["spec_id"]}
        ctx.state["untouched"] = ctx.state["untouched"]
        await fetch(spec_id=water["spec_id"], call=OrchestratorCall(state=ctx.state, turn_id="t"))
        return {"status": "Counting water", "text": "counted"}

    monkeypatch.setattr(seed, "apply_stored_choice", apply)
    events: list[Any] = []
    ctx = NodeCtx(
        key=TurnKey("user-1", "conv", 1),
        inputs={"message": QUESTION},
        state=state,
        transcript=Transcript(),
        emit=events.append,
        stop=StopScope(),
    )
    node = seed.seed_node(executor=_Steps(), definition_surface=ScriptedSurface(), fetch=fetch)
    await node.run(ctx, None)
    return state, events


async def test_the_seed_node_emits_each_key_it_wrote(monkeypatch: pytest.MonkeyPatch) -> None:
    """The `seed` node emits each key whose value it replaced, the fetch's
    write through the raw state included, and no key it left or wrote back
    unchanged."""
    state, events = await _chip_seed_written(monkeypatch)

    (written,) = [event for event in events if isinstance(event, SeedWritten)]
    assert set(written.state) == {ORCHESTRATOR_SPECS_KEY, ORCHESTRATOR_APPLIED_KEY, "fetched"}
    assert written.state == {key: state[key] for key in written.state}


async def test_the_seed_nodes_written_keys_are_copies(monkeypatch: pytest.MonkeyPatch) -> None:
    """A write to the turn state after the `seed` node emitted its keys,
    nested values included, leaves the event as it was."""
    state, events = await _chip_seed_written(monkeypatch)
    (written,) = [event for event in events if isinstance(event, SeedWritten)]

    water = _block("water")["spec_id"]
    state["fetched"]["frames"].append({"n": 2})
    state[ORCHESTRATOR_SPECS_KEY][water]["resolved"]["rendered_sentence"] = "moved"
    assert written.state["fetched"] == {"frames": [{"n": 1}]}
    assert written.state[ORCHESTRATOR_SPECS_KEY][water] == _block("water")
