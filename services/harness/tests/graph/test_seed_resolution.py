"""A seeded turn reads every fact about a seed from dfo-apis' own description of its dataset.

The browser hands over a Spec block. `harness.graph`'s `seed` node keeps its
spec_id, identity and operations, describes the dataset again by its spec_id
through data-mcp's `resolve_definition` (route 4's `{"base": id}`), reads the
definition route 6 stores for it, and stores the described part as a definite
search part the orchestrator's agent fetches or plans from. These tests run
data-mcp in process over a `SearchStub` serving recorded route 4 answers and the
tests' own datasets, the stub serving route 6 as the process's dfo-apis client
(`serving_apis`), and the turn on the loop (`tests.support.graph.graph_turns`) over
Postgres.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from data_mcp.definitions.identity import canonicalize, spec_id_for
from harness.agents.host.events import SeedWritten
from harness.graph.nodes import seed
from harness.graph.seeds import SEED_STEP_TOOL, resolve_seed, take_seeds
from harness.pipeline.execution.ledger import InMemoryRunLedger
from harness.plan.search.answer import ANSWER_ENTRY_KEY, block_source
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
from testkit.harness.data_mcp_definitions import (
    DataMcpDefinitions,
    SearchStub,
    StubDataset,
    described_part,
    problem,
    serving_apis,
)
from testkit.harness.scripted import ScriptedSurface
from testkit.harness.scripted_genai import ScriptedGenai, Step, reply, text_part
from testkit.harness.scripted_tools import (
    ask_user_call,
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


def _dataset(name: str, *, window: Mapping[str, Any] | None = None) -> StubDataset:
    """A dataset named `name`: a definite part and a route 6 definition over `window`,
    every year by default, under an id of its own."""
    dataset_id = spec_id_for(canonicalize({"seed": name}))
    return StubDataset(
        part=described_part(dataset_id, f"the reading {name}"),
        definition={
            "identity_version": 2,
            "shape": {"variable": f"Count_{name}"},
            "roles": {"place": ["country/KEN"]},
            "window": dict(window or {"kind": "all"}),
        },
    )


def _forged_kenya() -> dict[str, Any]:
    """Kenya's Spec block as the browser might post it, with every fact it could restate
    changed: its `resolved` names Uganda, with other counts, and its identity binds
    Uganda. The spec_id is Kenya's."""
    forged = copy.deepcopy(KENYA.seed_spec)
    forged["definition"]["identity"]["roles"] = {"recipient": ["country/UGA"]}
    forged["resolved"] = {
        "rendered_sentence": "Gross ODA disbursements to Uganda",
        "entities": [{"role": "recipient", "ref": "country/UGA", "label": "Uganda"}],
        "coverage": {"dimensions": [{"label": "recipients", "count": 1}]},
        "headline": {"year": 2019, "observations": 7},
    }
    return forged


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
    seeds slot, as `harness.studio` opens it, describing seeds through
    `definition_surface`, whose stub serves route 6 too, on the `on` surface, the
    agent answering from `script`; run it to its first pause or its end."""
    models = scripted_models(orchestrator=script)
    nodes = opening_nodes(
        scripted_orchestrator(executor=executor, definition_surface=definition_surface),
        models,
        executor=executor,
        definition_surface=definition_surface,
    )
    driver = TurnDriver(engine, graph=opening_graph(nodes))
    inputs = {} if slot is None else {"seeds": slot}
    async with serving_apis(definition_surface.search):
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
) -> None:
    """Both seeds reach the agent as definite parts with their operations, ahead of
    its first call, and are stored as a search stores its parts, read from `seed`:
    each stored block keeps the part dfo-apis described the dataset with."""
    water = _dataset("water")
    surface = DataMcpDefinitions(served=[KENYA, water])

    turn = await _run(pg_engine, seeds([KENYA, water]), surface)

    assert turn.visited[:2] == ["seed", "orchestrate"]
    assert _SEEDED in turn.read
    assert [(p["status"], p["spec_id"], p["operations"]) for p in turn.parts] == [
        ("definite", KENYA.id, [RANK]),
        ("definite", water.id, [RANK]),
    ]
    assert turn.steps["seeds"]["summary"] == "received 2 of 2 dataset(s) from Search"
    stored = turn.state[ORCHESTRATOR_SPECS_KEY]
    assert set(stored) == {KENYA.id, water.id}
    assert stored[KENYA.id][ANSWER_ENTRY_KEY] == KENYA.part
    assert [(r["spec_id"], r["origin"]) for r in turn.state[ORCHESTRATOR_SEARCHES_KEY]] == [
        (KENYA.id, "seed"),
        (water.id, "seed"),
    ]
    assert sorted(surface.search.read) == sorted([KENYA.id, water.id])


async def test_a_seeds_window_is_the_one_its_stored_definition_asks_for(
    pg_engine: AsyncEngine,
) -> None:
    """The part the agent reads states the years the dataset's route 6 definition asks
    for, completed from its coverage, as a search part does."""
    later = _dataset("later", window={"kind": "range", "from": 2015})

    turn = await _run(pg_engine, seeds([later]), DataMcpDefinitions(served=[later]))

    (part,) = turn.parts
    assert part["window"] == {"start": 2015, "end": 2024, "source": "coverage"}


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
) -> None:
    """On the download surface the hand-back follows the turn's budgets: it offers
    fetch alone, once, for two seeds, and says their operations cannot run."""
    water = _dataset("water")

    turn = await _run(
        pg_engine,
        seeds([KENYA, water]),
        DataMcpDefinitions(served=[KENYA, water]),
        on="download",
    )

    assert _SEEDED_ON_DOWNLOAD in turn.read
    assert "plan" not in turn.read.split('{"parts"')[0]
    assert [p["spec_id"] for p in turn.parts] == [KENYA.id, water.id]


async def test_a_turn_with_no_seeds_reaches_the_agent_with_the_question_alone(
    pg_engine: AsyncEngine,
) -> None:
    surface = DataMcpDefinitions()

    turn = await _run(pg_engine, None, surface)

    assert turn.visited[:2] == ["seed", "orchestrate"]
    assert turn.read.endswith(f"\n{QUESTION}")
    assert turn.steps == {}
    assert ORCHESTRATOR_SEARCHES_KEY not in turn.state
    assert surface.search.posted == []


async def test_a_single_reference_seed_spec_fails_its_step_and_the_agent_reads_the_question(
    pg_engine: AsyncEngine,
) -> None:
    reference = {"spec_id": KENYA.id, "content_version": "cv_" + "0" * 32}

    turn = await _run(pg_engine, reference, DataMcpDefinitions(served=[KENYA]))

    assert turn.steps["seeds"]["refusal"]["code"] == "seed_reference_unused"
    assert turn.visited[:2] == ["seed", "orchestrate"]
    assert turn.read.endswith(f"\n{QUESTION}")


async def test_a_label_the_browser_changed_is_never_read_and_search_names_the_entity(
    pg_engine: AsyncEngine,
) -> None:
    """The browser's block for Kenya names Uganda, in its `resolved` and in its
    identity. dfo-apis' description of the dataset names Kenya, so the stored block and
    the part the agent reads do, nothing in session state or the agent's request says
    Uganda, and the describe posts the spec_id alone."""
    surface = DataMcpDefinitions(served=[KENYA])

    turn = await _run(pg_engine, seeds([_forged_kenya()]), surface)

    assert turn.steps["seeds"]["outcome"] == "ok"
    stored = turn.state[ORCHESTRATOR_SPECS_KEY][KENYA.id]
    assert ("where", "Kenya") in {
        (entity.role, entity.label) for entity in block_source(stored).entities
    }
    (part,) = turn.parts
    assert part["resolved"] == KENYA.part["sentence"]
    assert "Uganda" not in json.dumps(turn.state)
    assert "Uganda" not in turn.read
    assert surface.search.posted == [("/v2/search/resolve", {"base": KENYA.id})]
    assert surface.search.read == [KENYA.id]


def _elsewhere() -> dict[str, Any]:
    """Kenya's part naming another dataset: the same reading over 2024 alone."""
    return {
        **KENYA.part,
        "dataset": {"id": _dataset("elsewhere").id, "href": "/v2/datasets/elsewhere"},
    }


_REFUSED = problem(404, "dataset_unknown", "fix", "No stored definition has the id.")

_STALE_ANSWERS: dict[str, tuple[dict[str, Any] | None, str]] = {
    "another-spec-id": (
        {"status": "definite", "parts": [_elsewhere()]},
        f"Search now resolves it to another dataset ({_dataset('elsewhere').id})",
    ),
    "no-data": (
        {
            "status": "no_data",
            "parts": [
                {
                    "index": 0,
                    "status": "no_data",
                    "refusal": {"code": "no_series", "detail": "No series", "action": "fix"},
                }
            ],
        },
        "Search finds no data for it (no_series)",
    ),
    "no-dataset": (
        {
            "status": "definite",
            "parts": [{key: value for key, value in KENYA.part.items() if key != "dataset"}],
        },
        "Search's answer for it names no dataset to retrieve",
    ),
    "refused": (None, "Search no longer resolves it (dataset_unknown)"),
}


@pytest.mark.parametrize("answer", sorted(_STALE_ANSWERS))
async def test_a_seed_search_no_longer_resolves_as_it_did_is_dropped_with_its_reason(
    pg_engine: AsyncEngine, answer: str
) -> None:
    """dfo-apis describes Kenya's id as another dataset, with no data, as a part naming
    no dataset, or refuses the id. The seed fails its step and the agent is told why it
    was left out; the other seed reaches it as a definite part."""
    envelope, reason = _STALE_ANSWERS[answer]
    other = _dataset("water")
    search = SearchStub(
        [other],
        answer={KENYA.id: envelope} if envelope is not None else None,
        refuse={KENYA.id: _REFUSED} if envelope is None else None,
    )

    turn = await _run(pg_engine, seeds([KENYA, other]), DataMcpDefinitions(search=search))

    refusal = turn.steps["seed-0"]["refusal"]
    assert refusal["code"] == "seed_dropped"
    assert refusal["retry_mode"] == "do_not_retry"
    assert refusal["message"] == f"seed 0 is left out: {reason}. Search for it again to add it."
    assert turn.steps["seeds"]["summary"] == "received 1 of 2 dataset(s) from Search"
    assert [part["spec_id"] for part in turn.parts] == [other.id]
    assert (
        f'"dataset 1 from Search" was left out: {reason}. Tell the user, and say that '
        "searching for it again may find it." in turn.read
    )
    assert list(turn.state[ORCHESTRATOR_SPECS_KEY]) == [other.id]
    assert search.read == [other.id]


_UNAVAILABLE = problem(503, "service_unavailable", "retry", "dfo-apis is restarting.")


async def test_a_seed_data_mcp_cannot_resolve_fails_unavailable_and_the_agent_answers(
    pg_engine: AsyncEngine,
) -> None:
    """dfo-apis cannot be reached for the one seed. The seed's step and the count fail
    `service_unavailable`, and the agent is told to answer from the question, which it
    does."""
    search = SearchStub([KENYA], refuse={KENYA.id: _UNAVAILABLE})

    turn = await _run(pg_engine, seeds([KENYA]), DataMcpDefinitions(search=search))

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


async def test_a_seed_dfo_apis_cannot_describe_fails_unavailable_and_the_other_reaches_the_agent(
    pg_engine: AsyncEngine,
) -> None:
    """dfo-apis cannot be reached for one of two seeds: that seed fails
    `service_unavailable` and the other reaches the agent."""
    education, water = _dataset("education"), _dataset("water")
    search = SearchStub([education, water], refuse={education.id: _UNAVAILABLE})

    turn = await _run(pg_engine, seeds([education, water]), DataMcpDefinitions(search=search))

    assert turn.steps["seed-0"]["refusal"]["code"] == "service_unavailable"
    assert turn.steps["seeds"]["outcome"] == "ok"
    assert [part["spec_id"] for part in turn.parts] == [water.id]


async def test_seeds_resolve_together_and_the_turn_waits_for_the_slowest(
    pg_engine: AsyncEngine,
) -> None:
    """Each answer is held for a tenth of a recorded resolve's own time. The three
    requests are in flight at once, so the seeds take as long as the slowest answer,
    well short of their sum."""
    datasets = [_dataset(name) for name in _RECORDED_MS]
    delay_s = {
        dataset.id: ms / 10_000 for dataset, ms in zip(datasets, _RECORDED_MS.values(), strict=True)
    }
    search = SearchStub(datasets, delay_s=delay_s)

    turn = await _run(pg_engine, seeds(datasets), DataMcpDefinitions(search=search))

    assert [part["spec_id"] for part in turn.parts] == [dataset.id for dataset in datasets]
    assert search.peak == len(datasets)
    added = max(end for _, end in search.spans) - min(start for start, _ in search.spans)
    assert max(delay_s.values()) <= added < 0.7 * sum(delay_s.values())


async def test_a_seed_is_described_by_its_spec_id_alone() -> None:
    """`resolve_seed` describes the dataset by its spec_id, with no edit, and holds the
    definition route 6 stores for it beside the part."""
    (taken,) = take_seeds(seeds([_forged_kenya()]), record_step=None)
    surface = DataMcpDefinitions(served=[KENYA])

    async with serving_apis(surface.search):
        answer = await resolve_seed(surface, taken)

    assert surface.calls == [{"spec_id": KENYA.id}]
    assert answer.part == KENYA.part
    assert answer.definition == KENYA.definition


def _forged(seed_spec: Mapping[str, Any]) -> dict[str, Any]:
    """A Spec block whose version 1 identity does not hash to the spec_id it names."""
    forged = copy.deepcopy(dict(seed_spec))
    forged["definition"]["identity"] = {"identity_version": "spec1", "seed": "forged"}
    return forged


def _misnamed(seed_spec: Mapping[str, Any], spec_id: str) -> dict[str, Any]:
    """`seed_spec` whose definition names `spec_id`, another seed's."""
    misnamed = copy.deepcopy(dict(seed_spec))
    misnamed["definition"]["spec_id"] = spec_id
    return misnamed


def _undefined(seed_spec: Mapping[str, Any]) -> dict[str, Any]:
    """`seed_spec` with no definition."""
    return {key: value for key, value in seed_spec.items() if key != "definition"}


@pytest.mark.parametrize(
    ("bad", "code"),
    [
        pytest.param(
            lambda good: _forged(_dataset("kenya").seed_spec), "identity_mismatch", id="forged"
        ),
        pytest.param(
            lambda good: _misnamed(_dataset("kenya").seed_spec, good.id),
            "seed_invalid",
            id="misnamed",
        ),
        pytest.param(
            lambda good: _undefined(_dataset("kenya").seed_spec), "seed_invalid", id="undefined"
        ),
    ],
)
async def test_a_seed_that_cannot_be_read_fails_its_own_step_and_the_other_reaches_the_agent(
    pg_engine: AsyncEngine, bad: Any, code: str
) -> None:
    """A seed whose identity does not hash to its spec_id, whose definition names
    another spec_id, or that carries no definition fails its own step before
    anything is described; the seed beside it reaches the agent."""
    good = _dataset("education")
    surface = DataMcpDefinitions(served=[good, _dataset("kenya")])

    turn = await _run(pg_engine, seeds([good, bad(good)]), surface)

    assert turn.steps["seed-1"]["refusal"]["code"] == code
    assert turn.steps["seeds"]["summary"] == "received 1 of 2 dataset(s) from Search"
    assert [part["spec_id"] for part in turn.parts] == [good.id]
    assert list(turn.state[ORCHESTRATOR_SPECS_KEY]) == [good.id]
    assert surface.search.described() == [good.id]


async def test_a_turn_with_no_seed_it_can_read_reaches_the_agent_with_the_question_alone(
    pg_engine: AsyncEngine,
) -> None:
    turn = await _run(
        pg_engine, seeds([_undefined(_dataset("education").seed_spec)]), DataMcpDefinitions()
    )

    assert turn.steps["seed-0"]["refusal"]["code"] == "seed_invalid"
    assert turn.visited[:2] == ["seed", "orchestrate"]
    assert turn.read.endswith(f"\n{QUESTION}")
    assert ORCHESTRATOR_SEARCHES_KEY not in turn.state


@pytest.mark.parametrize("contradicts", [False, True], ids=["a-copy", "another-block"])
async def test_a_seed_naming_an_earlier_seed_s_spec_id_fails_its_own_step_and_the_first_stands(
    pg_engine: AsyncEngine, contradicts: bool
) -> None:
    """One spec_id is one seed: a repeat is refused whether it copies the first
    or carries another `resolved` block and other operations under the same id."""
    first = _dataset("education")
    repeat = copy.deepcopy(first.seed_spec)
    operations: Sequence[Mapping[str, Any]] = ()
    if contradicts:
        repeat["resolved"] = {"rendered_sentence": "another reading"}
        operations = (RANK,)
    slot = [*seeds([first], operations=()), *seeds([repeat], operations=operations)]

    turn = await _run(pg_engine, slot, DataMcpDefinitions(served=[first]))

    refusal = turn.steps["seed-1"]["refusal"]
    assert refusal["code"] == "seed_duplicate"
    assert refusal["message"] == (
        f"seed 1 names the dataset seed 0 names ({first.id}); a dataset is handed "
        "over once, and the first stands"
    )
    ((spec_id, operations_read),) = [(p["spec_id"], p["operations"]) for p in turn.parts]
    assert (spec_id, operations_read) == (first.id, [])


async def test_a_seeded_turn_takes_its_seeds_once_across_a_pause(pg_engine: AsyncEngine) -> None:
    """A seeded turn that pauses on `ask_user` resumes without running `seed`
    again: one hand-back and one set of its steps across the turn, which then
    completes. The hand-back follows the user's question in every request,
    the resumed one included."""
    steps = _Steps()
    surface = DataMcpDefinitions(served=[KENYA])
    driver, paused, turn = await _turn(
        pg_engine,
        seeds([KENYA]),
        executor=steps,
        definition_surface=surface,
        script=[
            reply(ask_user_call("Which donors?", "DAC members", "All")),
            reply(text_part("Here are the donors.")),
        ],
    )
    async with serving_apis(surface.search):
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
    assert surface.search.described() == [KENYA.id]


class _Describes(_Steps):
    """`_Steps` that answers the `describe_frame` calls an approved plan's run makes."""

    async def __call__(self, *, tool: str, args: dict[str, Any], **_: Any) -> Any:
        assert tool == "describe_frame", tool
        return {"outcome": "ok", "view": {"dimensions": [{"name": "observationAbout"}]}}


async def test_a_seeded_turn_takes_its_seeds_once_across_a_plan_approval(
    pg_engine: AsyncEngine,
) -> None:
    """A seeded turn that pauses on a plan's approval resumes without running
    `seed` again: one hand-back and one set of its steps across the turn,
    which then completes. The hand-back follows the user's question in every
    request, the resumed one included."""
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

    async with serving_apis(surface.search):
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
    kept = {KENYA.id: KENYA.seed_spec}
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
        water = _dataset("water")
        ctx.state[ORCHESTRATOR_SPECS_KEY] = {**kept, water.id: water.seed_spec}
        ctx.state[ORCHESTRATOR_APPLIED_KEY] = {"spec_id": water.id}
        ctx.state["untouched"] = ctx.state["untouched"]
        await fetch(spec_id=water.id, call=OrchestratorCall(state=ctx.state, turn_id="t"))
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

    water = _dataset("water").id
    state["fetched"]["frames"].append({"n": 2})
    state[ORCHESTRATOR_SPECS_KEY][water]["definition"]["spec_id"] = "moved"
    assert written.state["fetched"] == {"frames": [{"n": 1}]}
    assert written.state[ORCHESTRATOR_SPECS_KEY][water] == _dataset("water").seed_spec
