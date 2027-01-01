"""The events the turn graph's nodes emit beside the loop's."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from harness.agents.orchestrator.run import ModelResponded, TextDelta, ToolsAnswered
from harness.wire.frames import ExpectedCard

if TYPE_CHECKING:
    # `harness.agents.planner.pydantic_run` imports this module indirectly, so its names are
    # imported for typing only.
    from harness.agents.planner.pydantic_run import PlannerAnswers, PlannerResponse
    from harness.pipeline.surface.tool_surface import ToolCallResult


@dataclass(frozen=True)
class PlannerStarted:
    revising: bool
    pick: bool = False


@dataclass(frozen=True)
class AgentStatus:
    """The status line Studio shows as an `orchestrate` entry starts."""

    text: str
    failure: dict[str, Any] | None = None


@dataclass(frozen=True)
class CardsExpected:
    cards: tuple[ExpectedCard, ...]


@dataclass(frozen=True)
class QuestionsJudged:
    """The questions the open turn brought that are fit to name the session, each with the index of
    its turn, 0 for one asked before the session began. With `alone`, the ones kept from the
    turns before are dropped.
    """

    fit: tuple[tuple[int, str], ...]
    alone: bool = False


@dataclass(frozen=True)
class SessionTitled:
    """The title work has finished. `title` is `None` when the session keeps the one it has."""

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
    """How a plan step ended, emitted once per step with an ending, after the run is over.

    A failed step states its call's refusal as `result` when that refusal is what stopped it, else
    `failure`. `duration_ms` is its last call's, `None` for an ending only the run's outcome states.
    `run_id` is `None` for a run no ledger has. `years_beside` is the source's line on the years
    around the one it serves.
    """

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
    """A copy of each turn state key `seed` wrote, for cards drawn before any later event."""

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
