"""Stored plans and run submissions in forms earlier releases wrote.

Each form function takes a plan or submission as this release stores it, as JSON, and returns the
earlier form. This release's readers refuse all but `accepting_provider_difference`, which reads but
hashes to another revision.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

from harness.db import plan_rewrite
from harness.db.jsonb import to_json_param
from harness.db.legacy_steps import legacy_digest, legacy_revision
from harness.db.plan_rewrite import Analysis, Row, Targets
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

type _Json = dict[str, Any]


def bound_refs_as_a_map(value: _Json) -> _Json:
    legacy = copy.deepcopy(value)
    for source in legacy["workflow"]["sources"]:
        if entities := source.get("entities"):
            source["bound_refs"] = {
                entity["label"].casefold(): [entity["ref"]] for entity in entities
            }
    assert any("bound_refs" in source for source in legacy["workflow"]["sources"])
    return legacy


def _requirements(value: _Json) -> list[_Json]:
    return (
        value["evidence_requirements"]
        if "evidence_requirements" in value
        else value["requirements"]
    )


def whole_over_the_sector(value: _Json) -> _Json:
    """`value` with a dataset requirement that is the whole of the first over every sector, with a
    separate operation and step. Search derives no sector whole, so `WholeOf.axis` does not take
    that axis.
    """
    legacy = copy.deepcopy(value)
    requirements = _requirements(legacy)
    part = next(r for r in requirements if r["kind"] == "dataset")
    whole_id = f"{part['id']}_all_sectors"
    whole = {**copy.deepcopy(part), "id": whole_id}
    whole["whole_of"] = {"part": part["id"], "axis": "sector"}
    requirements.insert(requirements.index(part) + 1, whole)
    steps = legacy["workflow"]["steps"]
    if translation := legacy.get("translation"):
        operations = translation["operations"]
        retrieve = next(
            op
            for op in operations
            if op["kind"] == "retrieve" and op["requirement_id"] == part["id"]
        )
        operations.insert(
            operations.index(retrieve) + 1,
            {**retrieve, "id": whole_id, "requirement_id": whole_id},
        )
        step = next(s for s in steps if s["operation_id"] == retrieve["id"])
    else:
        step = next(s for s in steps if s["tool"]["name"] == "get_data")
    steps.insert(
        steps.index(step) + 1,
        {**copy.deepcopy(step), "id": whole_id, "operation_id": whole_id},
    )
    return legacy


def rolling_past_the_data(plan: _Json, *, past: int = 2) -> _Json:
    """`plan` with a growth whose rolling end states a newest year `past` years after the dataset's
    last year, which `Plan` refuses with a `RollingPlanError`. With `past` 0 this release reads
    the plan.
    """
    legacy = copy.deepcopy(plan)
    dataset = next(r for r in legacy["evidence_requirements"] if r["kind"] == "dataset")
    dataset["period_end_open"] = True
    start, end = dataset["period"]["start"], dataset["period"]["end"] + past
    retrieve = next(
        op
        for op in legacy["translation"]["operations"]
        if op["kind"] == "retrieve" and op["requirement_id"] == dataset["id"]
    )
    step = next(s for s in legacy["workflow"]["steps"] if s["operation_id"] == retrieve["id"])
    rolling = {"window_end": {"anchor": "latest", "offset": 0}}
    window = {"window_start": start, "window_end": end, "rolling": rolling}
    legacy["evidence_requirements"].append(
        {
            "kind": "growth",
            "id": "rolling_growth",
            "decision_ids": [],
            "input_id": dataset["id"],
            **window,
        }
    )
    legacy["translation"]["operations"].append(
        {
            "kind": "growth",
            "id": "rolling_growth",
            "requirement_id": "rolling_growth",
            "input": retrieve["id"],
            **window,
        }
    )
    legacy["translation"]["terminal"].append("rolling_growth")
    legacy["workflow"]["steps"].append(
        {
            "id": "rolling_growth",
            "operation_id": "rolling_growth",
            "tool": {"server": "analysis-mcp", "name": "growth"},
            "args": {"window_start": str(start), "window_end": str(end)},
            "bindings": {"frame_ref": {"from_step": step["id"], "output": "frame_ref"}},
            "input_schema_hash": "0" * 64,
        }
    )
    legacy["workflow"]["terminal_steps"].append("rolling_growth")
    return legacy


_PROVIDER_ALIGNED = frozenset({"comparison", "sum_of", "share_of", "quotient"})


def accepting_provider_difference(plan: _Json) -> _Json:
    """`plan` with each calculation over a provider scope stored with `accept_provider_difference`.
    The live model drops that field on read, so the plan hashes to another revision than the one
    it was stored under.
    """
    legacy = copy.deepcopy(plan)
    aligned = [r for r in legacy["evidence_requirements"] if r["kind"] in _PROVIDER_ALIGNED]
    assert aligned
    for requirement in aligned:
        requirement["accept_provider_difference"] = True
    return legacy


def _legacy_conversation(
    rows: list[Row],
    legacy: Callable[[_Json], _Json],
    *,
    submission: bool,
    principal: str,
    conversation_id: str,
) -> Analysis:
    """The writes that leave the conversation `rows` as an earlier release stored it, each plan in
    the form `legacy` gives.

    Every value that names or hashes a plan is computed from the legacy plan, as the earlier writers
    computed it. `harness.db.plan_rewrite` makes the writes.
    """
    values = {
        (row.table, row.key, column): plan_rewrite.loaded(stored)
        for row in rows
        for column, stored in row.texts.items()
    }
    found = Analysis()
    for (table, _, _), value in values.items():
        if plan_rewrite._BY_NAME[table].transcript:
            continue
        for _, plan, _ in plan_rewrite.plans(value):
            found.revisions[legacy_revision(plan)] = legacy_revision(legacy(plan))
    checked = Analysis()
    runs = plan_rewrite._check_runs(
        checked, rows, values, principal=principal, conversation_id=conversation_id
    )
    assert not checked.problems, checked.details
    plan_rewrite._rewrite(
        found,
        rows,
        values,
        runs,
        Targets(name="legacy", plan=legacy),
        principal=principal,
        conversation_id=conversation_id,
    )
    assert not found.problems, found.details
    if submission:
        for row in rows:
            held, record_text = row.texts.get("submission"), row.texts.get("record")
            if row.table != "runs" or held is None or record_text is None:
                continue
            changed = found.updates.setdefault((row.table, row.key), {})
            stored = legacy(json.loads(changed.get("submission", held)))
            record = json.loads(changed.get("record", record_text))
            record["submission_digest"] = legacy_digest(record, stored)
            changed["submission"] = to_json_param(stored)
            changed["record"] = to_json_param(record)
    return found


async def store_legacy(
    engine: AsyncEngine,
    legacy: Callable[[_Json], _Json],
    *,
    submission: bool,
    conversation: int | None = None,
) -> None:
    async with engine.begin() as conn:
        raw = await conn.get_raw_connection()
        driver = raw.driver_connection
        assert driver is not None
        conversations = await driver.fetch(
            "SELECT id, principal, conversation_id FROM conversations "
            "WHERE $1::bigint IS NULL OR id = $1",
            conversation,
        )
        for record in conversations:
            rows = await plan_rewrite.read_rows(driver, record["id"])
            found = _legacy_conversation(
                rows,
                legacy,
                submission=submission,
                principal=record["principal"],
                conversation_id=record["conversation_id"],
            )
            await plan_rewrite._write(
                driver,
                pk=record["id"],
                lease_lapsed=False,
                rows=rows,
                found=found,
                rewrite_id="legacy",
                targets="legacy",
            )
        # `_write` records what it wrote, as a rewrite does, but the earlier writers recorded
        # nothing.
        await conn.execute(
            text(
                f"DROP TABLE {plan_rewrite.BACKUP_TABLE}, {plan_rewrite.MAP_TABLE}, "
                f"{plan_rewrite.CONVERSATIONS_TABLE}"
            )
        )
