"""The plan-rewrite fixtures: seeded plans, the clock fixture and the rewrite runner."""

from __future__ import annotations

import copy
import hashlib
import io
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import rfc8785
from dfo_analysis_engine.spec.hashed_fields import revision_content
from harness.agents.orchestrator.run import StoredHistory
from harness.cards.records.plan import PlanRecord
from harness.db import plan_rewrite
from harness.db.plan_rewrite import TABLES, Mode, Targets
from harness.graph.nodes.orchestrate import AgentHandBack, carried_record
from harness.pipeline.execution.entry import ApprovedWork, approved_work, run_candidate
from harness.pipeline.execution.ledger import (
    RequestAuthorisation,
    SourcePolicy,
    idempotency_key,
    submission_content,
)
from harness.pipeline.surface.context import ledger_conversation_id
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.state.plan_slots import PLAN_STATE_KEY
from harness.turn import transcript
from harness.turn.conversation.approval import ApprovalDecision, ApprovalRecord
from harness.turn.conversation.pending import PendingInterrupt
from harness.turn.conversation.store.store import StudioStore
from harness.turn.run_tables import admit_on, store_plan_on
from harness.turn.segment import SEGMENT_TTL_S
from harness.turn.slots.asks import CarriedRef, TurnInput
from harness.turn.slots.keys import ORCHESTRATOR_PLAN_RAN_STATUS
from harness.turn.store import SPECS_KEY, TurnStore
from harness.wire.frames import PlanApproved
from pydantic_ai import Conversation
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.usage import RequestUsage
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from ..plan.legacy_plans import served
from ..studio.store_clock import StoreClock

CORPUS = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "plan" / "legacy_compiled_plans.json").read_text()
)


PRINCIPAL = "user-1"


APPROVED_AT = datetime(2026, 11, 30, tzinfo=UTC)


_ADMITTED_AT = datetime(2026, 11, 30, 1, tzinfo=UTC)


SPEC = "spec_" + "0" * 32


# `harness.graph.nodes.plan_done._PLAN_RECORD_CHARS`.
_PLAN_RECORD_CHARS = 2_000


type Json = dict[str, Any]


def entry_naming(tool: str, skip: int = 0) -> Json:
    return served(
        [
            entry
            for entry in CORPUS
            if any(step["tool"]["name"] == tool for step in entry["plan"]["workflow"]["steps"])
        ][skip]
    )


def first_spec(value: Mapping[str, Any]) -> str:
    return next(
        s["args"]["spec_id"] for s in value["workflow"]["steps"] if s["tool"]["name"] == "get_data"
    )


def reading_rewrite(spec_from: str | None, spec_to: str) -> Callable[[Json], Json]:
    """A target setting the first `get_data` step of a plan or submission to read
    `spec_to`, when it reads `spec_from` (any spec when `None`)."""

    def rewrite(value: Json) -> Json:
        if spec_from is not None and first_spec(value) != spec_from:
            return value
        moved = copy.deepcopy(value)
        step = next(s for s in moved["workflow"]["steps"] if s["tool"]["name"] == "get_data")
        step["args"]["spec_id"] = spec_to
        return moved

    return rewrite


MOVED = Targets(
    name="test-moved", plan=reading_rewrite(None, SPEC), submission=reading_rewrite(None, SPEC)
)


@dataclass(frozen=True)
class Seeded:
    pk: int
    conversation_id: str
    revision: str
    run_id: str
    idempotency_key: str
    segment_id: str
    store: StudioStore


def run_of(plan: Plan, approved: Plan, *, ledger_id: str, request: bool) -> tuple[Any, Json, str]:
    """The run of `approved` and its submission, and the revision its plan is
    stored under. `request` admits it as the removed direct-recipe route did:
    its submission's revision and authorisation's `graph_digest` are its
    workflow's digest (`harness.db.legacy_request_runs.legacy_graph_digest`), its plan is stored
    under that digest, and its key names the recipe and the submission digest."""
    work = approved_work(approved, approver=PRINCIPAL, conversation_id=ledger_id)
    assert isinstance(work, ApprovedWork)
    if not request:
        run = run_candidate(
            work.submission,
            authorisation=work.authorisation,
            idempotency_key=work.idempotency_key,
            now=_ADMITTED_AT,
        )
        return run, submission_content(work.submission), plan_revision(approved)
    assert plan.workflow is not None
    digest = hashlib.sha256(rfc8785.dumps(revision_content(plan.workflow))).hexdigest()
    submission = work.submission.model_copy(update={"revision": digest})
    run = run_candidate(
        submission,
        authorisation=work.authorisation,
        idempotency_key=work.idempotency_key,
        now=_ADMITTED_AT,
    )
    run = run.model_copy(
        update={
            "authorisation": RequestAuthorisation(
                source_policy=SourcePolicy.model_validate(
                    run.authorisation.source_policy.model_dump(mode="json")
                ),
                expires_at=_ADMITTED_AT + timedelta(hours=1),
                task="Total aid to Ethiopia",
                recipe_id="total_of_two",
                recipe_revision="r3",
                graph_digest=digest,
                limits={"steps": 8, "concurrent_steps": 2},
                parameter_origins={},
                at=_ADMITTED_AT,
            ),
            "idempotency_key": idempotency_key(
                caller=PRINCIPAL,
                conversation_id=ledger_id,
                task=f"direct:total_of_two:r3:{run.submission_digest}",
            ),
        }
    )
    return run, submission_content(submission), digest


def _carried_history(plan_record: str) -> StoredHistory:
    """An orchestrator conversation that called `plan` and read `plan_record`."""
    return StoredHistory(
        conversation=Conversation(
            messages=[
                ModelRequest(parts=[UserPromptPart("Total aid to Ethiopia?")]),
                ModelResponse(parts=[ToolCallPart("plan", {}, tool_call_id="call_1")]),
                ModelRequest(parts=[ToolReturnPart("plan", plan_record, tool_call_id="call_1")]),
                ModelResponse(
                    parts=[TextPart("Here it is.")],
                    usage=RequestUsage(input_tokens=900, output_tokens=40),
                ),
            ]
        )
    )


# A search result block as the turn's state holds it under `SPECS_KEY`.
SPEC_BLOCK: Final = {"spec_id": "spec_1", "label": "ODA, total", "unit": "USD"}


async def _import_run(conn: AsyncConnection, pk: int, run: Any, approved: Plan) -> None:
    """Store `run` and `approved` as the removed ADK importer stored a ledger's
    runs: the record and the plan as JSON objects, and no submission when the
    ledger held none."""
    await conn.execute(
        text(
            "INSERT INTO runs (conversation, run_id, record, submission, retrievals) "
            "VALUES (:pk, :run_id, CAST(:record AS jsonb), CAST(:submission AS jsonb), "
            "CAST(:retrievals AS jsonb))"
        ),
        {
            "pk": pk,
            "run_id": run.run_id,
            "record": json.dumps(run.model_dump(mode="json")),
            "submission": None,
            "retrievals": None,
        },
    )
    await conn.execute(
        text(
            "INSERT INTO run_keys (conversation, idempotency_key, run_id) "
            "VALUES (:pk, :key, :run_id)"
        ),
        {"pk": pk, "key": run.idempotency_key, "run_id": run.run_id},
    )
    await conn.execute(
        text(
            "INSERT INTO run_plans (conversation, revision, plan) "
            "VALUES (:pk, :revision, CAST(:plan AS jsonb))"
        ),
        {
            "pk": pk,
            "revision": plan_revision(approved),
            "plan": json.dumps(approved.model_dump(mode="json")),
        },
    )


async def seed(
    engine: AsyncEngine,
    clock: StoreClock,
    conversation_id: str,
    *,
    tool: str = "sum_of",
    request: bool = False,
    imported: bool = False,
    carried: bool = False,
    user_text: str = "Total aid to Ethiopia?",
) -> Seeded:
    """A conversation holding one approved corpus plan, its run and its turn, with
    its lease lapsed. `imported` stores the run as the removed ADK importer did,
    with no submission. `carried` keeps the orchestrator's conversation, which
    read the plan's record, as the previous turn's carried conversation, and opens
    the turn on it. `user_text` is the turn's opening message."""
    plan = Plan.model_validate(entry_naming(tool)["plan"])
    approved = plan.approve(at=APPROVED_AT)
    revision = plan_revision(approved)
    ledger_id = ledger_conversation_id(PRINCIPAL, conversation_id)
    record_of_plan = PlanRecord.from_plan(approved)

    store = StudioStore(engine, **clock.store_kwargs)
    state = await store.create(PRINCIPAL, conversation_id)
    segment_id = store.claim_segment(PRINCIPAL, conversation_id)
    state.turns = [
        {"user": user_text, "assistant": "a", "plans": [record_of_plan.model_dump(mode="json")]}
    ]
    state.approvals.append(
        ApprovalRecord(
            revision=revision,
            approver=PRINCIPAL,
            decision=ApprovalDecision.APPROVED,
            at=APPROVED_AT,
            conversation_id=conversation_id,
            interrupt_id="int_1",
            plan_version=1,
            auth_enforced=True,
        )
    )
    state.record_approved(
        PlanApproved(
            event="plan.approved",
            seq=0,
            plan_version_id="pv_1",
            version=1,
            revision=revision,
            title="Total aid",
            steps=[],
            choices=[],
        )
    )
    state.pending["int_1"] = PendingInterrupt(
        adk_id="int_1", kind="plan", plan_version=1, plan_revision=revision
    )
    inputs: Json = {}
    if carried:
        # As `close_turn` keeps the `orchestrate` node's `carried_record`, and
        # the next turn's `TurnInput` names it (studio.py).
        history = _carried_history(record_of_plan.render(budget=_PLAN_RECORD_CHARS))
        state.carried_history = {
            "turn": len(state.turns),
            **carried_record(history, model_name="gemini-test"),
        }
        inputs = TurnInput(
            message=user_text,
            history="full",
            carried_from=CarriedRef.of(
                turn=len(state.turns), history=state.carried_history["history"]
            ),
        ).model_dump(mode="json")
    await store.save(PRINCIPAL, conversation_id)

    run, submission, stored_under = run_of(plan, approved, ledger_id=ledger_id, request=request)
    async with store.fenced(PRINCIPAL, conversation_id, segment_id) as (conn, pk):
        if imported:
            await _import_run(conn, pk, run, approved)
        else:
            # The direct-recipe route stored the plan it compiled, before approval.
            stored = plan if request else approved
            await store_plan_on(conn, pk, stored_under, stored.model_dump_json())
            await admit_on(conn, pk, run, submission=submission, now=_ADMITTED_AT)

    turn_state: Json = {
        "plan": approved.model_dump_json(),
        PLAN_STATE_KEY: approved.model_dump_json(),
    }
    turns = TurnStore(engine, clock=clock)
    cursor = await turns.open_turn(
        PRINCIPAL,
        conversation_id,
        segment_id=segment_id,
        turn_index=0,
        node="plan_done",
        inputs=inputs,
        state=turn_state,
        records=[transcript.user_message(user_text)],
    )
    hand_back = AgentHandBack(
        answers="plan",
        status=ORCHESTRATOR_PLAN_RAN_STATUS,
        text="The approved plan ran. Chart its frames and answer.",
        body={"plan_record": record_of_plan.render(budget=_PLAN_RECORD_CHARS)},
    ).model_dump(mode="json")
    await turns.advance(
        cursor,
        segment_id=segment_id,
        node="next",
        node_input=hand_back,
        state={**turn_state, SPECS_KEY: {"spec_1": SPEC_BLOCK}},
        lineage=None,
    )
    await clock.advance(SEGMENT_TTL_S + 1)
    return Seeded(
        pk=pk,
        conversation_id=conversation_id,
        revision=revision,
        run_id=run.run_id,
        idempotency_key=run.idempotency_key,
        segment_id=segment_id,
        store=store,
    )


async def plan_snapshot(engine: AsyncEngine) -> dict[str, list[str]]:
    """Every row of every table the tool reads, as JSON text, versions left out."""
    snapshot: dict[str, list[str]] = {}
    async with engine.connect() as conn:
        for table in TABLES:
            rows = await conn.execute(text(f"SELECT row_to_json(t)::text FROM {table.name} t"))
            snapshot[table.name] = sorted(
                json.dumps(
                    {
                        key: value
                        for key, value in json.loads(row[0]).items()
                        if key not in ("version", "updated_at")
                    }
                )
                for row in rows
            )
    return snapshot


async def run_rewrite(
    engine: AsyncEngine, mode: Mode, *, targets: Targets = plan_rewrite.CURRENT_TARGETS, **kw: Any
) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
    """Run `mode`; returns its status, its summary line and its conversation lines."""
    out, ids = io.StringIO(), io.StringIO() if mode is Mode.COUNT else None
    status = await plan_rewrite.run(
        engine, mode=mode, targets=targets, time_sql=StoreClock.SQL, out=out, ids=ids, **kw
    )
    start, summary, lines = job_lines(out, ids)
    assert start["event"] == "plan_rewrite_start"
    assert start["rewrite_id"] == summary["rewrite_id"]
    return status, summary, lines


def job_lines(
    out: io.StringIO, ids: io.StringIO | None
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """A job's start line, its summary and its conversation lines, which a count
    writes to `ids` alone. What it printed names no public id: each seeded one
    starts `conversation-`."""
    assert "conversation_id" not in out.getvalue()
    assert "conversation-" not in out.getvalue()
    start, *lines, summary = map(json.loads, out.getvalue().splitlines())
    if ids is not None:
        assert lines == []
        lines = [json.loads(line) for line in ids.getvalue().splitlines()]
    return start, summary, lines
