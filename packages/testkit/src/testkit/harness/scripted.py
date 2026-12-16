"""Deterministic stand-ins for the studio's injected dependencies, for tests and the scripted eval.

Each answers from fixed data with no LLM, no MCP call and no upstream:
`ScriptedExecutor` (the agent's and the canvas's tool calls),
`ScriptedPlannerModel` (the planner), `ScriptedSurface` (an approved
plan's steps) and `scripted_publish_result` (the completion gate's
publisher). Every frame is the one Kenyan life-expectancy series.

A real planner runs on a scripted model through `scripted_client`, a
google-genai client whose streamed calls answer from a script, which
`harness.agents.host.adapter.PlannerAdapter` takes as its `client`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from common.materialisation.frame_ref import FrameRef
from common.telemetry.mcp_middleware import WRITE_TOKEN_KEY
from google.genai import Client, types
from harness.agents.host.events import GraphEvent
from harness.pipeline.execution.completion import FramePublished
from harness.pipeline.surface.tool_surface import (
    ProgressCallback,
    ProgressReport,
    ToolCallResult,
    ToolSchema,
    ToolSurfaceUnavailableError,
    deliver_progress,
)
from harness.plan.model.plan import DecisionPick, plan_revision
from harness.plan.model.requirements import Unit
from harness.turn.node import NodeCtx

from testkit.harness.scripted_plan import (
    SCRIPTED_TOOL_SCHEMAS,
    scripted_aggregate_result,
    scripted_plan,
    scripted_version_result,
)

SCRIPTED_SPEC = "spec_" + "f" * 32
SCRIPTED_CV = "cv_" + "f" * 32
_FRAME_REF = {"spec_id": SCRIPTED_SPEC, "content_version": SCRIPTED_CV}

# The one-series fact summary a Kenyan card carries.
_FACT_SUMMARY = {
    "component_id": "cmp_scripted0001",
    "revision": 1,
    "series": [
        {
            "id": "ken",
            "label": "Kenya",
            "point_count": 64,
            "coordinates": {
                "unit": "Year",
                "stat_var": "dcid:LifeExpectancy_Person",
                "observationAbout": "country/KEN",
            },
            "first": 48.5,
            "last": 63.6,
        }
    ],
    "attribution": {
        "label": "WorldDevelopmentIndicators · 1 indicator(s)",
        "source_count": 1,
        "indicator_count": 1,
    },
    "window": {"start": "1960", "end": "2023"},
}


# The replayed cards state no partial period, since no dfo-apis mint stands behind
# them to say so (a minted card states `freshness.partial_period`).
_PROVENANCE = {
    "inputs": [_FRAME_REF],
    "sources": [
        {
            "id": "dc/base/WorldDevelopmentIndicators",
            "name": "World Development Indicators",
            "licence": "CC BY 4.0",
        }
    ],
    "freshness": {
        "data_through": "2023",
        "last_refreshed": "2026-06-30",
        "partial_period": False,
        "held": [],
    },
    "warnings": [],
    "generated_at": "2026-01-01T00:00:00Z",
    "citation": "World Development Indicators (2026).",
}


# The envelope's own provenance block, in the platform's resolved-revision
# shape (`inputs` is set per card).
_ENVELOPE_SOURCE_REF = "src_wdi"
_ENVELOPE_PROVENANCE = {
    "execution_ref": None,
    "sources": [
        {
            "id": _ENVELOPE_SOURCE_REF,
            "name": "World Development Indicators",
            "url": "https://databank.worldbank.org/source/world-development-indicators",
            "licence": "CC BY 4.0",
            "retrieved": "2026-06-30",
        }
    ],
    "freshness": {
        "data_through": "2023",
        "last_refreshed": "2026-06-30",
        "next_expected": None,
        "partial_period": False,
    },
    "warnings": [],
    "generated_at": "2026-01-01T00:00:00Z",
    "citation": "World Development Indicators (2026).",
    "refreshed_from": None,
}
_UNIT = "Year"
_Y_LABEL = "Life expectancy"


async def scripted_publish_result(frame: FrameRef) -> FramePublished:
    """Publish every frame at once, under a replay key read off its content
    version: there is no apis to publish to."""
    return FramePublished(replay_key=f"rpk_{frame.content_version.removeprefix('ocv_')}")


def _points(first: float, last: float, *, start: int, end: int) -> list[dict[str, Any]]:
    """One point a year from `start` to `end`, on a straight line from
    `first` to `last`, matching the fact summary's `point_count`."""
    span = end - start
    return [
        {"period": str(start + step), "value": round(first + (last - first) * step / span, 1)}
        for step in range(span + 1)
    ]


def _resolved_component(*, title: str, fact_summary: dict[str, Any]) -> dict[str, Any]:
    """The envelope's `component` for a scripted card, a line chart drawn
    from `fact_summary`'s series and window, in the shape of dfo-spec-kit's
    catalogue fixtures."""
    window = fact_summary["window"]
    series: list[dict[str, Any]] = [
        {
            "id": entry["id"],
            "label": entry["label"],
            "unit": _UNIT,
            "source_ref": _ENVELOPE_SOURCE_REF,
            "points": _points(
                entry["first"], entry["last"], start=int(window["start"]), end=int(window["end"])
            ),
        }
        for entry in fact_summary["series"]
    ]
    return {
        "type": "line_chart",
        "title": {"text": title, "authorship": "model"},
        "series": series,
        "x_axis": {"window": {"start": window["start"], "end": window["end"]}},
        "y_axis": {"label": _Y_LABEL, "scale": "linear", "range": {"min": None, "max": None}},
    }


def _component(
    component_id: str, *, title: str, frame_ref: dict[str, Any] | None
) -> dict[str, Any]:
    """A scripted `component.created` body: the resolved revision in
    `payload`, beside the harness's own fact summary and provenance."""
    resolved_ref = frame_ref or _FRAME_REF
    fact_summary = _FACT_SUMMARY
    catalog_version = "2026.8.0"
    return {
        "component_id": component_id,
        "revision": 1,
        "type": "line_chart",
        "catalog_version": catalog_version,
        "min_catalog_version": catalog_version,
        "payload": {
            "schema_version": 1,
            "catalog_version": catalog_version,
            "component_id": component_id,
            "revision": 1,
            "provenance": {"inputs": [resolved_ref], **_ENVELOPE_PROVENANCE},
            "component": _resolved_component(title=title, fact_summary=fact_summary),
        },
        "fact_summary": {**fact_summary, "component_id": component_id, "revision": 1},
        "provenance": {**_PROVENANCE, "inputs": [resolved_ref]},
    }


def _scripted_view() -> dict[str, Any]:
    """The describe_frame result for a scripted frame: one series."""
    return {
        "outcome": "ok",
        "frame_refs": [],
        "view": {
            "dimensions": [{"name": "stat_var", "values": ["dcid:LifeExpectancy_Person"]}],
            "period_grain": "year",
            "coverage": ["1960", "2023"],
            "series_count": 1,
        },
    }


class ScriptedExecutor:
    """Fixed results for `get_data`, `describe_frame` and a new card's
    `write_component`. `get_data` carries no component of its own: a card
    comes only from `write_component`, and every card is a line chart."""

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        del on_progress  # a fixed result reports no progress
        if tool == "get_data":
            return {
                "outcome": "ok",
                "frame_refs": [
                    {**_FRAME_REF, "spec_id": str(args.get("spec_id") or SCRIPTED_SPEC)}
                ],
                "summary": "64 observations · 1960 to 2023 · WorldDevelopmentIndicators",
            }
        if tool == "describe_frame":
            return _scripted_view()
        if tool == "write_component" and "component_id" not in args:
            intent = args.get("intent") or {}
            return {
                "outcome": "ok",
                "frame_refs": [],
                "component": _component(
                    "cmp_scripted0002",
                    title=str(intent.get("title") or "Scripted card"),
                    frame_ref=intent.get("frame_ref"),
                ),
                "summary": "created",
                # The grant a later Edit Card patch revises this card with
                # (`common.telemetry.mcp_middleware.WRITE_TOKEN_KEY`).
                WRITE_TOKEN_KEY: "cmw_scripted0002",
            }
        raise ValueError(f"no scripted answer for {tool!r}")


@dataclass(frozen=True)
class ModelRequest:
    """One streamed model call as `scripted_client` received it."""

    model: str
    contents: list[types.Content]
    config: types.GenerateContentConfig

    @property
    def system_text(self) -> str:
        """The system instruction's text (`instruction_text`)."""
        return instruction_text(self.config.system_instruction)


def instruction_text(instruction: object) -> str:
    """The text of a request's system instruction. Every model call goes through
    `harness.agents.models.gemini_wire.GeminiStream`, which sends the instruction as one string
    (`harness.agents.models.gemini_wire.in_canonical_form`); a request with none reads as no text.

    Raises:
        TypeError: If the instruction is in another shape.
    """
    if instruction is None:
        return ""
    if not isinstance(instruction, str):
        raise TypeError(f"the system instruction is not one string: {instruction!r}")
    return instruction


# What a scripted client answers a model call with.
type ScriptedAnswer = Callable[[ModelRequest], types.Part]


def scripted_client(answer: ScriptedAnswer) -> Client:
    """A google-genai client whose every streamed call answers with `answer(request)`.

    The answer streams as one chunk, a model turn of that one part finished with
    `STOP` and the usage of `SCRIPTED_USAGE`, as every real Gemini call reports
    one (a `full`-arm chain whose calls report none resets). Everything else a model class reads off a client is a
    real `Client`'s, so the planner takes it as `harness.agents.host.adapter.PlannerAdapter`'s
    `client`, and the orchestrator's model as its genai client
    (`harness.agents.models.gemini_model.gemini_model`), each driven by one script over
    the requests it puts on the wire.
    """
    client = Client(api_key="scripted")

    async def stream(
        *,
        model: str,
        contents: types.ContentListUnion | types.ContentListUnionDict,
        config: types.GenerateContentConfigOrDict | None = None,
    ) -> AsyncIterator[types.GenerateContentResponse]:
        # The planner sends a list of contents. Any other form fails validation here.
        listed = contents if isinstance(contents, list) else [contents]
        request = ModelRequest(
            model=model,
            contents=[types.Content.model_validate(content) for content in listed],
            config=types.GenerateContentConfig.model_validate(config or {}),
        )
        return _one_chunk(answer(request))

    # The client is this function's own, so its one streaming method is replaced
    # outright.
    client.aio.models.generate_content_stream = stream
    return client


# The usage every scripted call reports: a plausible small prompt, far under
# `CARRIED_HISTORY_TOKEN_CAP`.
SCRIPTED_USAGE = types.GenerateContentResponseUsageMetadata(
    prompt_token_count=1_000, candidates_token_count=20, total_token_count=1_020
)


async def _one_chunk(part: types.Part) -> AsyncIterator[types.GenerateContentResponse]:
    yield types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=[part]),
                finish_reason=types.FinishReason.STOP,
            )
        ],
        usage_metadata=SCRIPTED_USAGE,
    )


class ScriptedPlannerModel:
    """A `PlannerModel` with no model.

    Drafts the canned plan `testkit.harness.scripted_plan.scripted_plan` builds. A
    re-entry -- a replan after a refusal, or a user amendment -- redrafts the
    same steps as the next version rather than reasoning about which one it
    is, since there is no model to reason with.
    """

    async def __call__(
        self,
        *,
        ctx: NodeCtx[GraphEvent],
        question: str,
        readings: Sequence[Mapping[str, Any]],
        prior_plan: dict[str, Any] | None = None,
        refusal: dict[str, Any] | None = None,
        amendment: str | None = None,
        canvas_digest: dict[str, Any] | None = None,
        conversation_digest: dict[str, Any] | None = None,
        pick: DecisionPick | None = None,
        answer: dict[str, Any] | None = None,
        restart: bool = False,
    ) -> dict[str, Any]:
        # No model runs, so nothing is recorded or emitted, and no ask is
        # ever answered. It drafts the same canned plan whatever the
        # readings name, and keeps no record of its own for `restart` to clear.
        del ctx, readings, refusal, amendment, canvas_digest, conversation_digest, pick, answer
        del restart
        plan = scripted_plan(question, spec_id=None)
        if prior_plan is not None:
            prior_version = int(prior_plan.get("version", 1))
            plan = plan.model_copy(
                update={"version": prior_version + 1, "previous_version": prior_version}
            )
        return {
            "plan": plan.model_dump(mode="json"),
            "summary": {"version": plan.version, "revision": plan_revision(plan)},
        }

    async def revise(
        self,
        *,
        ctx: NodeCtx[GraphEvent],
        prior_plan: dict[str, Any],
        evidence_requirements: Sequence[Mapping[str, Any]],
        inherits: Mapping[str, str],
        picked: Collection[str] = (),
        units: Mapping[str, Unit] | None = None,
    ) -> dict[str, Any]:
        """Refuse: the canned plan pins no source, so no switch reaches it."""
        del ctx, prior_plan, evidence_requirements, inherits, picked, units
        return {"refused": {"text": "The scripted planner revises no plan.", "code": None}}


class ScriptedSurface:
    """A `ToolSurface` over `testkit.harness.scripted_plan`'s own declared schemas.

    `list_tools()` answers `SCRIPTED_TOOL_SCHEMAS` verbatim -- the same
    objects `scripted_plan`'s workflow is compiled against -- so a canned
    plan's `input_schema_hash`/`output_schema_hash`/`implementation_version`
    pins always match what this surface declares. `call_tool` answers by
    `(op, arguments)`: a fixed manifest for `get_data`, and for
    `aggregate` the fixed result `scripted_plan.scripted_aggregate_result`
    states. Any other tool is unavailable.

    `get_data_progress` holds the reports a `get_data` call hands its
    caller's `on_progress`, in order, before it answers, standing in for
    data-mcp's reports while it waits on a background operation. It is
    empty unless a caller scripts it. A raising callback fails nothing
    (`harness.pipeline.surface.tool_surface.deliver_progress`).
    """

    def __init__(self, *, get_data_progress: Sequence[ProgressReport] = ()) -> None:
        self._get_data_progress = tuple(get_data_progress)

    async def list_tools(self) -> list[ToolSchema]:
        return list(SCRIPTED_TOOL_SCHEMAS)

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        if op == "get_data":
            if on_progress is not None:
                for report in self._get_data_progress:
                    deliver_progress(on_progress, report)
            spec_id = str(arguments.get("spec_id") or "")
            return ToolCallResult(
                is_error=False,
                structured_content=scripted_version_result(spec_id),
                text="scripted get_data result",
            )
        if op == "aggregate":
            return ToolCallResult(
                is_error=False,
                structured_content=scripted_aggregate_result(),
                text="scripted aggregate result",
            )
        raise ToolSurfaceUnavailableError(f"no scripted answer for {op!r}", retryable=False)
