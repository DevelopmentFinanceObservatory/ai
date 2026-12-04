"""`harness.db.plan_rewrite` over conversations the harness's own writers stored.

Each conversation holds a corpus plan approved and run, written as the harness
writes it: the turn record, approval, approved-plan frame and paused plan
interrupt `StudioStore.save` stores, the `run_plans` row, run, submission and key
(`store_plan_on`, `admit_on`), a turn whose state holds the plan under the keys
`approve` and the planner store it by (escaped JSON strings), the `plan_done`
hand-back naming the plan by its 12-character prefix, and the user's opening
message. `_MOVED` is a target form that changes one step's argument, so the
plan's revision moves; `_BACK`, registered as its inverse, moves it back.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import io
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import rfc8785
from dfo_analysis_engine.hashed_fields import revision_content
from executor.ledger import (
    RequestAuthorisation,
    SourcePolicy,
    idempotency_key,
    stored_run,
    submission_content,
    submission_digest,
)
from executor.run import ApprovedWork, Submission, approved_work, run_candidate
from harness.approval import ApprovalDecision, ApprovalRecord
from harness.conversation import ledger_conversation_id
from harness.db import plan_rewrite
from harness.db.jsonb import to_json_param
from harness.db.plan_rewrite import BACKUP_TABLE, MAP_TABLE, TABLES, Mode, Targets
from harness.graph.orchestrate import AgentHandBack
from harness.graph.state import ORCHESTRATOR_PLAN_RAN_STATUS
from harness.run_ledger import admit_on, store_plan_on
from harness.studio_state import _next_manifest, _PendingInterrupt
from harness.studio_store import SEGMENT_TTL_S, ConversationStale, SegmentLost, StudioStore
from harness.turn import transcript
from harness.turn_records import PlanRecord
from harness.wire import CompositionActor, PlanApproved
from planner.legacy_request_runs import legacy_graph_digest
from planner.legacy_steps import UnreadableCode, UnreadablePlanError, legacy_revision
from planner.plan import PLAN_STATE_KEY, Plan, plan_revision
from planner.workflow import Workflow
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from ..store_clock import StoreClock

_CORPUS = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "legacy_compiled_plans.json").read_text()
)
_PRINCIPAL = "user-1"
_APPROVED_AT = datetime(2026, 11, 30, tzinfo=UTC)
_ADMITTED_AT = datetime(2026, 11, 30, 1, tzinfo=UTC)
_SPEC = "spec_" + "0" * 32
# `harness.graph.plan_done._PLAN_RECORD_CHARS`.
_PLAN_RECORD_CHARS = 2_000

type _Json = dict[str, Any]


def _entry_naming(tool: str, skip: int = 0) -> _Json:
    return [
        entry
        for entry in _CORPUS
        if any(step["tool"]["name"] == tool for step in entry["plan"]["workflow"]["steps"])
    ][skip]


def _first_spec(value: Mapping[str, Any]) -> str:
    return next(
        s["args"]["spec_id"] for s in value["workflow"]["steps"] if s["tool"]["name"] == "get_data"
    )


def _reading(spec_from: str | None, spec_to: str) -> Callable[[_Json], _Json]:
    """A target setting the first `get_data` step of a plan or submission to read
    `spec_to`, when it reads `spec_from` (any spec when `None`)."""

    def rewrite(value: _Json) -> _Json:
        if spec_from is not None and _first_spec(value) != spec_from:
            return value
        moved = copy.deepcopy(value)
        step = next(s for s in moved["workflow"]["steps"] if s["tool"]["name"] == "get_data")
        step["args"]["spec_id"] = spec_to
        return moved

    return rewrite


# The spec the first `get_data` step of the plan `_seed` stores reads by default.
_ORIGINAL = _first_spec(_entry_naming("sum_of")["plan"])
_MOVED = Targets(
    name="test-moved",
    inverse="test-back",
    plan=_reading(None, _SPEC),
    submission=_reading(None, _SPEC),
)
_BACK = Targets(
    name="test-back",
    inverse="test-moved",
    plan=_reading(_SPEC, _ORIGINAL),
    submission=_reading(_SPEC, _ORIGINAL),
)
# `_MOVED` registered with the identity as its inverse, which moves nothing back.
_MISPAIRED = Targets(
    name="test-mispaired",
    inverse="identity",
    plan=_MOVED.plan,
    submission=_MOVED.submission,
)
# `_MOVED` registered with no inverse, and `_MOVED` under a name never registered.
_UNPAIRED = Targets(
    name="test-unpaired", inverse=None, plan=_MOVED.plan, submission=_MOVED.submission
)
_UNREGISTERED = Targets(
    name="test-unregistered", inverse="test-back", plan=_MOVED.plan, submission=_MOVED.submission
)


@pytest.fixture(autouse=True)
def registered(monkeypatch: pytest.MonkeyPatch) -> None:
    for targets in (_MOVED, _BACK, _MISPAIRED, _UNPAIRED):
        monkeypatch.setitem(plan_rewrite.REGISTERED, targets.name, targets)


@dataclass(frozen=True)
class Seeded:
    pk: int
    conversation_id: str
    revision: str
    run_id: str
    idempotency_key: str
    segment_id: str
    store: StudioStore


def _run_of(plan: Plan, approved: Plan, *, ledger_id: str, request: bool) -> tuple[Any, _Json, str]:
    """The run of `approved` and its submission, and the revision its plan is
    stored under. `request` admits it as the removed direct-recipe route did:
    its submission's revision and authorisation's `graph_digest` are its
    workflow's digest (`submission.direct.graph_digest`), its plan is stored
    under that digest, and its key names the recipe and the submission digest."""
    work = approved_work(approved, approver=_PRINCIPAL, conversation_id=ledger_id)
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
                caller=_PRINCIPAL,
                conversation_id=ledger_id,
                task=f"direct:total_of_two:r3:{run.submission_digest}",
            ),
        }
    )
    return run, submission_content(submission), digest


async def _seed(
    engine: AsyncEngine,
    clock: StoreClock,
    conversation_id: str,
    *,
    tool: str = "sum_of",
    request: bool = False,
    user_text: str = "Total aid to Ethiopia?",
) -> Seeded:
    """A conversation holding one approved corpus plan, its run and its turn, with
    its lease lapsed. `user_text` is the turn's opening message."""
    plan = Plan.model_validate(_entry_naming(tool)["plan"])
    approved = plan.approve(at=_APPROVED_AT)
    revision = plan_revision(approved)
    ledger_id = ledger_conversation_id(_PRINCIPAL, conversation_id)
    record_of_plan = PlanRecord.from_plan(approved)

    store = StudioStore(engine, **clock.store_kwargs)
    state = await store.create(_PRINCIPAL, conversation_id)
    segment_id = store.claim_segment(_PRINCIPAL, conversation_id)
    state.turns = [
        {"user": user_text, "assistant": "a", "plans": [record_of_plan.model_dump(mode="json")]}
    ]
    state.approvals.append(
        ApprovalRecord(
            revision=revision,
            approver=_PRINCIPAL,
            decision=ApprovalDecision.APPROVED,
            at=_APPROVED_AT,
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
    state.pending["int_1"] = _PendingInterrupt(
        adk_id="int_1", kind="plan", plan_version=1, plan_revision=revision
    )
    await store.save(_PRINCIPAL, conversation_id)

    run, submission, stored_under = _run_of(plan, approved, ledger_id=ledger_id, request=request)
    async with store.fenced(_PRINCIPAL, conversation_id, segment_id) as (conn, pk):
        # The direct-recipe route stored the plan it compiled, before approval.
        stored = plan if request else approved
        await store_plan_on(conn, pk, stored_under, stored.model_dump_json())
        await admit_on(conn, pk, run, submission=submission, now=_ADMITTED_AT)
        turn_state = {
            "plan": approved.model_dump_json(),
            PLAN_STATE_KEY: approved.model_dump_json(),
        }
        hand_back = AgentHandBack(
            answers="plan",
            status=ORCHESTRATOR_PLAN_RAN_STATUS,
            text="The approved plan ran. Chart its frames and answer.",
            body={"plan_record": record_of_plan.render(budget=_PLAN_RECORD_CHARS)},
        ).model_dump(mode="json")
        turn = (
            await conn.execute(
                text(
                    "INSERT INTO turn_cursors (conversation, turn_index, node, node_input, "
                    "status, inputs, state) VALUES (:pk, 0, 'next', CAST(:node_input AS json), "
                    "'done', CAST('{}' AS json), CAST(:state AS json)) RETURNING id"
                ),
                {
                    "pk": pk,
                    "node_input": to_json_param(hand_back),
                    "state": to_json_param(turn_state),
                },
            )
        ).scalar_one()
        message = transcript.user_message(user_text)
        await conn.execute(
            text(
                "INSERT INTO agent_records (turn, seq, agent, kind, body) "
                "VALUES (:turn, 0, :agent, :kind, CAST(:body AS json))"
            ),
            {
                "turn": turn,
                "agent": message.agent,
                "kind": message.kind,
                "body": to_json_param(message.body),
            },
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


async def _snapshot(engine: AsyncEngine) -> dict[str, list[str]]:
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


async def _run(
    engine: AsyncEngine, mode: Mode, *, targets: Targets | None = None, **kw: Any
) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
    """Run `mode`; returns its status, its summary line and its conversation lines."""
    out = io.StringIO()
    status = await plan_rewrite.run(
        engine, mode=mode, targets=targets, time_sql=StoreClock.SQL, out=out, **kw
    )
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert lines[0]["event"] == "plan_rewrite_start"
    assert lines[0]["rewrite_id"] == lines[-1]["rewrite_id"]
    return status, lines[-1], lines[1:-1]


async def _one(engine: AsyncEngine, sql: str, **params: Any) -> Any:
    async with engine.connect() as conn:
        return (await conn.execute(text(sql), params)).one()


async def _all(engine: AsyncEngine, sql: str) -> list[Any]:
    async with engine.connect() as conn:
        return list((await conn.execute(text(sql))).all())


@pytest.fixture
async def clock(pg_engine: AsyncEngine) -> StoreClock:
    return await StoreClock.start(pg_engine)


# --- the rewrite --------------------------------------------------------------------


async def test_a_moved_revision_is_rewritten_everywhere_and_its_run_rekeyed(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await _seed(pg_engine, clock, "conversation-1")
    before = await _snapshot(pg_engine)

    status, summary, lines = await _run(pg_engine, Mode.COUNT, targets=_MOVED)
    assert (status, summary["revisions_moving"], summary["rewrite_id"]) == (0, 1, None)
    status, summary, lines = await _run(pg_engine, Mode.DRY_RUN, targets=_MOVED)
    assert (status, summary["revisions_moving"], lines[0]["outcome"]) == (0, 1, "would_rewrite")
    assert await _snapshot(pg_engine) == before

    status, summary, lines = await _run(pg_engine, Mode.APPLY, targets=_MOVED)
    assert (status, summary["rewritten"], summary["runs_rekeyed"]) == (0, 1, 1)
    assert lines[0]["outcome"] == "rewritten"
    assert seeded.revision[:12] not in json.dumps(await _snapshot(pg_engine))

    revision, plan = await _one(pg_engine, "SELECT revision, plan FROM run_plans")
    record, submission = await _one(pg_engine, "SELECT record, submission FROM runs")
    keys = await _all(pg_engine, "SELECT idempotency_key, run_id FROM run_keys")
    state, node_input, cursor_version = await _one(
        pg_engine, "SELECT state::text, node_input::text, version FROM turn_cursors"
    )
    (lease,) = await _one(pg_engine, "SELECT lease_segment_id FROM conversations")
    stored = json.loads(plan)
    assert revision == legacy_revision(stored) == plan_revision(Plan.model_validate(stored))
    assert (revision != seeded.revision, _first_spec(stored)) == (True, _SPEC)
    for key in ("plan", PLAN_STATE_KEY):
        assert Plan.model_validate_json(json.loads(state)[key]).approved_revision == revision
    assert f"Plan {revision[:12]} " in json.loads(node_input)["body"]["plan_record"]
    run = stored_run(record)
    assert run.submission_digest == submission_digest(
        submission=Submission.model_validate(submission),
        source_policy=run.authorisation.source_policy,
    )
    ledger_id = ledger_conversation_id(_PRINCIPAL, seeded.conversation_id)
    key = idempotency_key(caller=_PRINCIPAL, conversation_id=ledger_id, task=f"plan:{revision}")
    assert (run.idempotency_key, keys) == (key, [(key, seeded.run_id)])
    assert (lease, cursor_version) == (None, 1)

    loaded = await StudioStore(pg_engine, **clock.store_kwargs).load(
        _PRINCIPAL, seeded.conversation_id
    )
    assert loaded is not None
    assert loaded.pending["int_1"].plan_revision == revision
    assert [approval.revision for approval in loaded.approvals] == [revision]
    assert loaded.turns[0]["plans"][0]["revision"] == revision

    after = await _snapshot(pg_engine)
    status, summary, _ = await _run(pg_engine, Mode.APPLY, targets=_MOVED)
    assert (status, summary["revisions_moving"], summary["rewritten"]) == (0, 0, 0)
    assert await _snapshot(pg_engine) == after


async def test_at_this_release_nothing_moves_and_every_byte_stays(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    for index, tool in enumerate(("sum_of", "quotient_of", "share_of", "growth", "rank")):
        await _seed(pg_engine, clock, f"conversation-{index}", tool=tool)
    await _seed(pg_engine, clock, "conversation-request", request=True)
    before = await _snapshot(pg_engine)

    for mode in (Mode.COUNT, Mode.DRY_RUN, Mode.APPLY):
        status, summary, lines = await _run(pg_engine, mode)
        assert (status, summary["revisions_moving"], summary["model_drift"]) == (0, 0, 0)
        assert (summary["conversations"], summary["idle"], lines) == (6, 6, [])
        assert (summary["request_runs"], summary["run_plans_mismatch"]) == (1, 0)
        assert summary["legacy_shapes"]["run_plans.plan"] > 0
    assert await _snapshot(pg_engine) == before


async def test_a_plan_the_live_model_hashes_otherwise_is_drift_and_left_whole(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await _seed(pg_engine, clock, "conversation-1")
    accepting = copy.deepcopy(_entry_naming("compare")["plan"])
    requirement = next(
        r for r in accepting["evidence_requirements"] if r.get("kind") == "comparison"
    )
    requirement["accept_provider_difference"] = True
    async with pg_engine.begin() as conn:
        await store_plan_on(conn, seeded.pk, legacy_revision(accepting), json.dumps(accepting))
    before = await _snapshot(pg_engine)

    for mode in (Mode.COUNT, Mode.APPLY):
        status, summary, lines = await _run(pg_engine, mode, targets=_MOVED)
        assert (status, summary["model_drift"], summary["rewritten"]) == (1, 1, 0)
        assert summary["remainder"] == {"model_drift": [seeded.pk]}
        assert lines[0]["reason"] == "model_drift"
    assert await _snapshot(pg_engine) == before


async def _perturb_run_digest(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE runs SET record = jsonb_set(record, '{submission_digest}', "
                "to_jsonb(repeat('0', 64)))"
            )
        )


async def _perturb_spec_digest(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "INSERT INTO turn_specs (turn, spec_id, seq, block, digest) "
                "SELECT id, 'spec_1', 0, CAST('{\"a\": 1}' AS json), repeat('0', 64) "
                "FROM turn_cursors"
            )
        )


async def _perturb_approval(engine: AsyncEngine) -> None:
    (state,) = await _one(engine, "SELECT state::text FROM turn_cursors")
    held = json.loads(state)
    plan = json.loads(held["plan"])
    plan["approved_revision"] = "0" * 64
    held["plan"] = json.dumps(plan, separators=(",", ":"), ensure_ascii=False)
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE turn_cursors SET state = CAST(:state AS json)"),
            {"state": to_json_param(held)},
        )


@pytest.mark.parametrize(
    "perturb",
    [_perturb_run_digest, _perturb_spec_digest, _perturb_approval],
    ids=["run digest", "spec digest", "approved revision"],
)
async def test_a_stored_hash_that_does_not_recompute_leaves_the_conversation_whole(
    pg_engine: AsyncEngine, clock: StoreClock, perturb: Callable[[AsyncEngine], Any]
) -> None:
    seeded = await _seed(pg_engine, clock, "conversation-1")
    await perturb(pg_engine)
    before = await _snapshot(pg_engine)

    status, summary, _ = await _run(pg_engine, Mode.APPLY, targets=_MOVED)

    assert (status, summary["remainder"]) == (1, {"verify_failed": [seeded.pk]})
    assert await _snapshot(pg_engine) == before


async def test_two_plans_landing_on_one_revision_are_a_collision(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await _seed(pg_engine, clock, "conversation-1")
    other = Plan.model_validate(_entry_naming("rank")["plan"])
    async with pg_engine.begin() as conn:
        await store_plan_on(conn, seeded.pk, plan_revision(other), other.model_dump_json())
    # A form no stored row names yet, so only the map itself collides.
    one_form = _reading(None, _SPEC)(other.model_dump(mode="json"))
    before = await _snapshot(pg_engine)

    status, summary, _ = await _run(
        pg_engine,
        Mode.APPLY,
        targets=Targets(
            name="test-collide", inverse=None, plan=lambda plan: copy.deepcopy(one_form)
        ),
    )

    assert (status, summary["remainder"]) == (1, {"collision": [seeded.pk]})
    assert await _snapshot(pg_engine) == before


async def test_an_unreadable_target_skips_its_conversation_and_the_run_goes_on(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    first = await _seed(pg_engine, clock, "conversation-1")
    second = await _seed(pg_engine, clock, "conversation-2")
    before = await _snapshot(pg_engine)

    def unreadable(record: _Json) -> _Json:
        raise UnreadablePlanError("", UnreadableCode.NOT_OBJECT, "not an object")

    status, summary, _ = await _run(
        pg_engine,
        Mode.APPLY,
        targets=Targets(name="test-unreadable", inverse=None, plan=_MOVED.plan, record=unreadable),
    )

    assert (status, summary["conversations"]) == (1, 2)
    assert summary["remainder"] == {"unreadable": [first.pk, second.pk]}
    assert await _snapshot(pg_engine) == before


async def test_a_live_lease_is_busy_and_a_lapsed_one_is_cleared_from_its_holder(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    lapsed = await _seed(pg_engine, clock, "conversation-1")
    live = StudioStore(pg_engine, **clock.store_kwargs)
    await live.create(_PRINCIPAL, "conversation-2")
    live.claim_segment(_PRINCIPAL, "conversation-2")
    await live.save(_PRINCIPAL, "conversation-2")
    (busy,) = await _one(
        pg_engine, "SELECT id FROM conversations WHERE conversation_id = 'conversation-2'"
    )

    status, summary, _ = await _run(pg_engine, Mode.APPLY, targets=_MOVED)

    assert (status, summary["busy"], summary["rewritten"]) == (3, 1, 1)
    assert summary["remainder"] == {"busy": [busy]}
    renewal = await lapsed.store.renew(_PRINCIPAL, lapsed.conversation_id, lapsed.segment_id)
    assert renewal.held is False
    with pytest.raises(SegmentLost):
        async with lapsed.store.fenced(_PRINCIPAL, lapsed.conversation_id, lapsed.segment_id):
            pass


async def test_a_turn_that_starts_during_a_rewrite_waits_and_then_reads_it(
    pg_engine: AsyncEngine, clock: StoreClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded = await _seed(pg_engine, clock, "conversation-1")
    turn = StudioStore(pg_engine, **clock.store_kwargs)
    await turn.load(_PRINCIPAL, seeded.conversation_id)
    written, release = asyncio.Event(), asyncio.Event()
    write = plan_rewrite._write

    async def held_write(*args: Any, **kwargs: Any) -> None:
        await write(*args, **kwargs)
        written.set()
        await release.wait()

    monkeypatch.setattr(plan_rewrite, "_write", held_write)
    rewrite = asyncio.create_task(_run(pg_engine, Mode.APPLY, targets=_MOVED))
    await written.wait()

    async def claim() -> None:
        turn.claim_segment(_PRINCIPAL, seeded.conversation_id)
        await turn.save(_PRINCIPAL, seeded.conversation_id)

    claiming = asyncio.create_task(claim())
    await asyncio.sleep(0.3)
    assert not claiming.done()
    release.set()
    assert (await rewrite)[0] == 0
    with pytest.raises(ConversationStale):
        await claiming

    fresh = await StudioStore(pg_engine, **clock.store_kwargs).load(
        _PRINCIPAL, seeded.conversation_id
    )
    assert fresh is not None
    (revision,) = await _one(pg_engine, "SELECT revision FROM run_plans")
    assert fresh.pending["int_1"].plan_revision == revision != seeded.revision


async def test_a_request_run_keyed_by_its_workflow_moves_with_its_workflow(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await _seed(pg_engine, clock, "conversation-1", request=True)

    status, summary, _ = await _run(pg_engine, Mode.APPLY, targets=_MOVED)

    assert (status, summary["request_runs"], summary["runs_rekeyed"]) == (0, 1, 1)
    revision, plan = await _one(pg_engine, "SELECT revision, plan FROM run_plans")
    record, submission = await _one(pg_engine, "SELECT record, submission FROM runs")
    keys = await _all(pg_engine, "SELECT idempotency_key FROM run_keys")
    stored = json.loads(plan)
    assert _first_spec(stored) == _SPEC
    assert revision == legacy_graph_digest(stored["workflow"]) == submission["revision"]
    assert revision == record["authorisation"]["graph_digest"]
    ledger_id = ledger_conversation_id(_PRINCIPAL, seeded.conversation_id)
    key = idempotency_key(
        caller=_PRINCIPAL,
        conversation_id=ledger_id,
        task=f"direct:total_of_two:r3:{record['submission_digest']}",
    )
    assert (record["idempotency_key"], keys) == (key, [(key,)])


async def test_a_prefix_beside_an_escaped_character_is_rewritten_byte_for_byte(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    plan = Plan.model_validate(_entry_naming("sum_of")["plan"]).approve(at=_APPROVED_AT)
    prefix = plan_revision(plan)[:12]
    await _seed(pg_engine, clock, "conversation-1", user_text=f"Is plan “{prefix}” right?")
    (body,) = await _one(pg_engine, "SELECT body::text FROM agent_records")
    assert f"\\u201c{prefix}\\u201d" in body

    status, _, _ = await _run(pg_engine, Mode.APPLY, targets=_MOVED)

    assert status == 0
    (revision,) = await _one(pg_engine, "SELECT revision FROM run_plans")
    (rewritten,) = await _one(pg_engine, "SELECT body::text FROM agent_records")
    assert rewritten == body.replace(prefix, revision[:12])


async def test_a_cursor_whose_child_rows_alone_change_is_bumped(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    plan = Plan.model_validate(_entry_naming("sum_of")["plan"]).approve(at=_APPROVED_AT)
    await _seed(
        pg_engine, clock, "conversation-1", user_text=f"Is {plan_revision(plan)[:12]} right?"
    )
    async with pg_engine.begin() as conn:
        await conn.execute(
            text("UPDATE turn_cursors SET state = CAST('{}' AS json), node_input = NULL")
        )

    assert (await _run(pg_engine, Mode.APPLY, targets=_MOVED))[0] == 0

    assert (await _one(pg_engine, "SELECT version FROM turn_cursors"))[0] == 1


# --- restore --------------------------------------------------------------------


async def test_a_restore_undoes_the_rewrite_and_keeps_what_was_written_since(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await _seed(pg_engine, clock, "conversation-1")
    seeded_rows = await _snapshot(pg_engine)
    status, applied, _ = await _run(pg_engine, Mode.APPLY, targets=_MOVED)
    assert status == 0

    # After the apply: a canvas edit, and a turn that admits a run of another plan.
    turn = StudioStore(pg_engine, **clock.store_kwargs)
    await turn.load(_PRINCIPAL, seeded.conversation_id)
    edited = await turn.mutate_composition(
        _PRINCIPAL,
        seeded.conversation_id,
        lambda manifest, _: _next_manifest(manifest, [], actor=CompositionActor.USER),
    )
    segment = turn.claim_segment(_PRINCIPAL, seeded.conversation_id)
    await turn.save(_PRINCIPAL, seeded.conversation_id)
    other = Plan.model_validate(_entry_naming("rank")["plan"]).approve(at=_APPROVED_AT)
    ledger_id = ledger_conversation_id(_PRINCIPAL, seeded.conversation_id)
    later, later_submission, _ = _run_of(other, other, ledger_id=ledger_id, request=False)
    async with turn.fenced(_PRINCIPAL, seeded.conversation_id, segment) as (conn, pk):
        await store_plan_on(conn, pk, plan_revision(other), other.model_dump_json())
        await admit_on(conn, pk, later, submission=later_submission, now=_ADMITTED_AT)
    await clock.advance(SEGMENT_TTL_S + 1)

    (moved,) = await _one(
        pg_engine, "SELECT plan FROM run_plans WHERE revision <> :r", r=plan_revision(other)
    )
    assert _first_spec(json.loads(moved)) == _SPEC
    status, summary, lines = await _run(pg_engine, Mode.RESTORE, restore_id=applied["rewrite_id"])
    assert (status, summary["rewritten"], lines[0]["outcome"]) == (0, 1, "restored")

    restored = await _snapshot(pg_engine)
    for table in ("conversation_turns", "conversation_approvals", "turn_cursors", "agent_records"):
        assert restored[table] == seeded_rows[table]
    plans = dict(await _all(pg_engine, "SELECT revision, plan FROM run_plans"))
    assert set(plans) == {seeded.revision, plan_revision(other)}
    keys = dict(await _all(pg_engine, "SELECT run_id, idempotency_key FROM run_keys"))
    assert keys == {seeded.run_id: seeded.idempotency_key, later.run_id: later.idempotency_key}
    (composition,) = await _one(pg_engine, "SELECT composition FROM conversations")
    assert isinstance(edited, type(_next_manifest(None, [], actor=CompositionActor.USER)))
    assert composition["revision"] == edited.revision
    loaded = await StudioStore(pg_engine, **clock.store_kwargs).load(
        _PRINCIPAL, seeded.conversation_id
    )
    assert loaded is not None
    assert loaded.pending["int_1"].plan_revision == seeded.revision

    again = await _run(pg_engine, Mode.RESTORE, restore_id=applied["rewrite_id"])
    assert (again[0], again[1]["already_restored"], again[1]["rewritten"]) == (0, 1, 0)


async def test_a_restore_that_restores_nothing_fails_and_drop_backup_removes_the_tables(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    seeded = await _seed(pg_engine, clock, "conversation-1")
    _, applied, _ = await _run(pg_engine, Mode.APPLY, targets=_MISPAIRED)

    status, summary, _ = await _run(pg_engine, Mode.RESTORE, restore_id="no-such-apply")
    assert (status, summary["nothing_to_restore"]) == (1, True)
    elsewhere = seeded.pk + 1
    status, summary, _ = await _run(
        pg_engine, Mode.RESTORE, restore_id=applied["rewrite_id"], conversations=[elsewhere]
    )
    assert (status, summary["remainder"]) == (1, {"not_in_rewrite": [elsewhere]})
    # Under an inverse that moves nothing back, the plan does not come back to
    # the revision the apply moved it from.
    status, summary, _ = await _run(pg_engine, Mode.RESTORE, restore_id=applied["rewrite_id"])
    assert (status, summary["remainder"]) == (1, {"map_mismatch": [seeded.pk]})
    assert await plan_rewrite.run(pg_engine, mode=Mode.DROP_BACKUP, conversations=[1]) == 2
    assert await plan_rewrite.run(pg_engine, mode=Mode.RESTORE, restore_id="") == 2
    with pytest.raises(ValueError):
        await plan_rewrite.run(
            pg_engine, mode=Mode.RESTORE, restore_id=applied["rewrite_id"], targets=_BACK
        )

    assert (await _run(pg_engine, Mode.DROP_BACKUP))[0] == 0
    for name in (BACKUP_TABLE, MAP_TABLE):
        assert (await _one(pg_engine, "SELECT to_regclass(:n)", n=name))[0] is None
    status, summary, _ = await _run(pg_engine, Mode.RESTORE, restore_id=applied["rewrite_id"])
    assert (status, summary["nothing_to_restore"]) == (1, True)


@pytest.mark.parametrize(
    "applied_under", [_UNPAIRED, _UNREGISTERED], ids=["unpaired", "unregistered"]
)
async def test_a_restore_with_no_registered_inverse_is_refused(
    pg_engine: AsyncEngine, clock: StoreClock, applied_under: Targets
) -> None:
    seeded = await _seed(pg_engine, clock, "conversation-1")
    _, applied, _ = await _run(pg_engine, Mode.APPLY, targets=applied_under)
    (recorded,) = await _one(
        pg_engine,
        f"SELECT DISTINCT targets FROM {MAP_TABLE} WHERE rewrite_id = :id",
        id=applied["rewrite_id"],
    )
    assert recorded == applied_under.name
    before = await _snapshot(pg_engine)

    status, summary, lines = await _run(pg_engine, Mode.RESTORE, restore_id=applied["rewrite_id"])

    assert (status, summary["remainder"]) == (1, {"no_inverse": [seeded.pk]})
    assert lines[0]["reason"] == "no_inverse"
    assert await _snapshot(pg_engine) == before


@pytest.mark.parametrize(
    "argv",
    [["--restore", ""], ["--drop-backup", "--conversation", "1"]],
    ids=["empty id", "drop one conversation"],
)
def test_the_command_line_refuses_a_mode_it_cannot_honour(argv: list[str]) -> None:
    assert plan_rewrite.main(argv) == 2


async def test_a_conversation_that_is_gone_is_reported(
    pg_engine: AsyncEngine, clock: StoreClock
) -> None:
    status, summary, _ = await _run(pg_engine, Mode.COUNT, conversations=[404])
    assert (status, summary["remainder"]) == (1, {"gone": [404]})


# --- substitution ----------------------------------------------------------------


_OLD, _NEW = "a" * 64, "b" * 64
_P, _Q = _OLD[:12], _NEW[:12]
_LOOKUP = {_OLD: _NEW, _P: _Q}


@pytest.mark.parametrize(
    ("value", "expected", "replaced"),
    [
        ({"revision": _OLD}, {"revision": _NEW}, 1),
        ({"text": f"“{_P}” and é{_OLD}"}, {"text": f"“{_Q}” and é{_NEW}"}, 2),
        (
            {"plan": json.dumps({"approved_revision": _OLD, "q": "é"})},
            {"plan": json.dumps({"approved_revision": _NEW, "q": "é"})},
            1,
        ),
        (
            {"plan": json.dumps({"q": f"é{_P}"}, ensure_ascii=False)},
            {"plan": json.dumps({"q": f"é{_Q}"}, ensure_ascii=False)},
            1,
        ),
        (
            {_OLD: [f"{_OLD}a", f"x{_OLD[:13]}"]},
            {_NEW: [f"{_OLD}a", f"x{_OLD[:13]}"]},
            1,
        ),
    ],
    ids=["plain", "beside escapes", "nested", "nested unescaped", "key and unbounded"],
)
def test_a_substitution_replaces_each_bounded_token_and_keeps_every_other_byte(
    value: _Json, expected: _Json, replaced: int
) -> None:
    def compact(v: Any) -> str:
        return json.dumps(v, separators=(",", ":"), ensure_ascii=False)

    for encode in (to_json_param, compact):
        assert plan_rewrite.substitute(encode(value), _LOOKUP) == (encode(expected), replaced)


def test_a_token_written_with_escapes_is_refused() -> None:
    escaped = '{"r": "\\u0061' + _OLD[1:] + '"}'
    assert json.loads(escaped) == {"r": _OLD}
    with pytest.raises(plan_rewrite.EscapedTokenError):
        plan_rewrite.substitute(escaped, _LOOKUP)


def test_the_frozen_workflow_digest_is_the_removed_writers_over_the_corpus() -> None:
    for entry in _CORPUS:
        workflow = entry["plan"]["workflow"]
        written = hashlib.sha256(
            rfc8785.dumps(revision_content(Workflow.model_validate(workflow)))
        ).hexdigest()
        assert legacy_graph_digest(workflow) == written == plan_rewrite.live_graph_digest(workflow)
