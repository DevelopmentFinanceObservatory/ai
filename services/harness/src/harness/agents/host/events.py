"""The events the turn graph's nodes emit beside the loop's own
(`harness.turn.events`), which the Studio translator turns into wire frames.

`orchestrate` emits its status line (`AgentStatus`) and the events of the
agent's run as they happen (`harness.agents.orchestrator.run`): answer text as
it streams, each whole model response, and each response's tool answers. On
a turn's first run it may emit the cards to expect (`CardsExpected`)
before the run's first event.
`planner` emits `PlannerStarted` as each entry starts, then each model response
(`PlannerResponse`) and each response's tool answers (`PlannerAnswers`) of its
run as they happen (`harness.agents.planner.pydantic_run`). `execute` emits
each progress report of a plan step as the executor sends it (`StepProgress`),
and once the run is over each step's ending (`StepSettled`), as does `seed` for
a run it carries on (`harness.graph.nodes.resume`). `seed` also emits the turn
state it wrote (`SeedWritten`). The work on the session's title, which runs
beside the graph (`harness.studio.session_title`), emits `QuestionsJudged` and
`SessionTitled`. `GraphEvent` is their union.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from harness.agents.orchestrator.run import ModelResponded, TextDelta, ToolsAnswered
from harness.wire.frames import ExpectedCard

if TYPE_CHECKING:
    # `harness.agents.planner.pydantic_run` reaches this module through
    # `harness.agents.planner.call` and `harness.graph.nodes.orchestrate`, so
    # its names are read for typing only.
    from harness.agents.planner.pydantic_run import PlannerAnswers, PlannerResponse
    from harness.pipeline.surface.tool_surface import ToolCallResult


@dataclass(frozen=True)
class PlannerStarted:
    """A `planner` entry starting: a revision of a plan on record
    (`revising`), and whether a pick on the plan card opened it (`pick`)."""

    revising: bool
    pick: bool = False


@dataclass(frozen=True)
class AgentStatus:
    """The status line Studio shows as an `orchestrate` entry starts:
    `text`, and `failure`, the refusal a plan failed with, when the
    hand-back it reads carries one."""

    text: str
    failure: dict[str, Any] | None = None


@dataclass(frozen=True)
class CardsExpected:
    """The cards the turn is likely to draw, in order
    (`harness.graph.nodes.expected_card`)."""

    cards: tuple[ExpectedCard, ...]


@dataclass(frozen=True)
class QuestionsJudged:
    """The questions the open turn brought that are fit to name the session, each
    with the index of its turn, 0 for one asked before the session began.
    With `alone`, the ones kept from the turns before are dropped."""

    fit: tuple[tuple[int, str], ...]
    alone: bool = False


@dataclass(frozen=True)
class SessionTitled:
    """The open turn's work on the session's title has finished, with a new `title`,
    or `None` when the session keeps the one it has."""

    title: str | None


@dataclass(frozen=True)
class StepProgress:
    """A progress report of the approved plan's step `step_id`, which calls
    `tool` and computes `verb` (`harness.pipeline.surface.arguments.step_verb`, the
    op itself when it is no verb): the report's `message`, if it has one, and the step's row on the
    plan card the user approved, its 1-based `position` among `count` rows,
    the row's `description` and whether its result answers the question
    (`gives_answer`). The four row fields are `None` when the card shows
    no row for the step."""

    step_id: str
    tool: str
    verb: str
    message: str | None
    position: int | None
    count: int | None
    description: str | None
    gives_answer: bool | None


@dataclass(frozen=True)
class StepSettled:
    """How plan step `step_id`, which calls `tool` and computes `verb` (as
    `StepProgress` names them), ended (`harness.pipeline.execution.outcomes.StepEnding`):
    `complete`, or failed. A complete step states `result`, the answer of its
    last call, to the tool `called`. A failed one states its own call's
    refusal as `result`, when that refusal is what stopped it, else
    `failure`, the `code`, `retry_mode` and `fix` its user's sentence reads
    (`harness.cards.plan_card.sentences.failure_sentence`). `duration_ms` is its last call's,
    `None` for an ending only the run's outcome states. Emitted once per step
    with an ending (`harness.pipeline.execution.outcomes.step_endings`) once the run is over.
    `run_id` names the run, `None` for one no ledger holds. `years_beside` is the line the step's
    source states on the years around the one it serves (`SelectedSource.years_beside`)."""

    step_id: str
    tool: str
    verb: str
    complete: bool
    failure: dict[str, Any] | None = None
    called: str | None = None
    result: ToolCallResult | None = None
    duration_ms: int | None = None
    run_id: str | None = None
    years_beside: str | None = None


@dataclass(frozen=True)
class SeedWritten:
    """A copy of the value of each turn state key the `seed` node wrote, taken
    as the node ends: the blocks, readings and applied chip of the datasets
    the user brought from Search or the chip the user clicked, which the
    cards the agent draws next read before any later event carries them."""

    state: dict[str, Any]


type GraphEvent = (
    AgentStatus
    | CardsExpected
    | QuestionsJudged
    | SessionTitled
    | TextDelta
    | ModelResponded
    | ToolsAnswered
    | PlannerStarted
    | PlannerResponse
    | PlannerAnswers
    | StepProgress
    | StepSettled
    | SeedWritten
)
