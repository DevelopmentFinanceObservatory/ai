"""Stored plans and run submissions in forms earlier releases wrote, which this
release's readers refuse.

Each form function takes a plan or a run submission as this release's writers
store it, as JSON, and returns the form an earlier writer stored:

- `bound_refs_as_a_map`: each workflow source's `bound_refs` as a map from the
  case-folded entity text to the refs Search bound for it, the form
  `SelectedSource.bound_refs` held before f3a95922f made it a tuple of
  `BoundEntity` rows.
- `whole_over_the_sector`: a dataset requirement that is the whole of the
  first one over the sector, an axis `WholeOf.axis` took until 589aac358 took
  a share's whole from Search, which derives no sector whole. A plan carries
  the whole's retrieval as its own translation operation and workflow step, as
  the compiler then emitted it, and a submission carries the step.
- `rolling_past_the_data`: a growth over the first dataset requirement whose
  rolling end states a newest year after the dataset's last year. The rolling
  checks held that newest year to the data's last year from ca93544d3 on, and
  `Plan` refuses it with a `RollingPlanError`.
- `accepting_provider_difference`: each calculation over a provider scope
  stored with `accept_provider_difference`, a field b7c1b6c97 removed. The
  live model drops it on read, so the plan reads but hashes to another
  revision than the one it was stored under (`model_drift`).

`store_legacy` writes a database's conversations as the earlier writers stored
them (`_legacy_conversation`).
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
    """`value`, a plan or submission, with each workflow source's `bound_refs`
    the map from each entity's case-folded text to its refs."""
    legacy = copy.deepcopy(value)
    for source in legacy["workflow"]["sources"]:
        if entities := source.get("entities"):
            source["bound_refs"] = {
                entity["label"].casefold(): [entity["ref"]] for entity in entities
            }
    assert any("bound_refs" in source for source in legacy["workflow"]["sources"])
    return legacy


def _requirements(value: _Json) -> list[_Json]:
    """A plan's evidence requirements, or a submission's requirements."""
    return (
        value["evidence_requirements"]
        if "evidence_requirements" in value
        else value["requirements"]
    )


def whole_over_the_sector(value: _Json) -> _Json:
    """`value`, a plan or submission, with a dataset requirement added after its
    first that is the whole of the first over every sector, retrieved by an
    operation and a step of its own over the first one's spec."""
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
    """`plan` with a growth over its first dataset requirement, carried out by
    its own operation and step, whose end follows the newest data and states
    as that newest year one `past` years after the dataset's last year. With
    `past` 0 the plan is one this release reads."""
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


# The requirement kinds `harness.plan.model.requirements._ProviderAligned` drops
# `accept_provider_difference` from.
_PROVIDER_ALIGNED = frozenset({"comparison", "sum_of", "share_of", "quotient"})


def accepting_provider_difference(plan: _Json) -> _Json:
    """`plan` with each calculation over a provider scope accepting a
    difference between its inputs' providers."""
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
    """The writes that leave the conversation `rows` hold as an earlier release
    stored it: every plan, in every column and plan card, in the form `legacy`
    gives, and each run's submission too when `submission`.

    Every value that names or hashes a plan follows it, as the earlier writers
    wrote them from the legacy plan: each revision and prefix is the legacy
    plan's own (`legacy_revision`), each `run_plans` row is keyed by it and
    holds compact text, and each run's digest is that of its stored submission
    (`legacy_digest`). `harness.db.plan_rewrite` makes these writes, with
    `legacy` as its plan target."""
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
    """Store every conversation `engine` holds, or only the row `conversation`,
    as an earlier release stored it, each plan in the form `legacy` gives and,
    when `submission`, each run's submission too (`_legacy_conversation`)."""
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
        # `_write` records what it wrote, as a rewrite does; the earlier
        # writers recorded nothing.
        await conn.execute(
            text(
                f"DROP TABLE {plan_rewrite.BACKUP_TABLE}, {plan_rewrite.MAP_TABLE}, "
                f"{plan_rewrite.CONVERSATIONS_TABLE}"
            )
        )
