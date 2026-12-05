"""Stored plans and run submissions in forms earlier releases wrote, which this
release's readers refuse.

Each function takes a plan or a run submission as this release's writers store
it, as JSON, and returns the form an earlier writer stored:

- `bound_refs_as_a_map`: each workflow source's `bound_refs` as a map from the
  case-folded entity text to the refs Search bound for it, the form
  `SelectedSource.bound_refs` held before f3a95922f made it a tuple of
  `BoundEntity` rows.
- `whole_over_the_sector`: a dataset requirement that is the whole of the
  first one over the sector, an axis `WholeOf.axis` took until 589aac358 took
  a share's whole from Search, which derives no sector whole.
- `rolling_past_the_data`: a growth over the first dataset requirement whose
  rolling end states a newest year after the dataset's last year. The rolling
  checks held that newest year to the data's last year from ca93544d3 on, and
  `Plan` refuses it with a `RollingPlanError`.

`store_legacy` writes one of these forms over every plan and run submission a
database holds.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

from harness.db.jsonb import to_json_param
from planner.plan import PLAN_STATE_KEY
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
    first that is the whole of the first over every sector."""
    legacy = copy.deepcopy(value)
    requirements = _requirements(legacy)
    part = next(r for r in requirements if r["kind"] == "dataset")
    whole = {**copy.deepcopy(part), "id": f"{part['id']}_all_sectors"}
    whole["whole_of"] = {"part": part["id"], "axis": "sector"}
    requirements.insert(requirements.index(part) + 1, whole)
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


async def store_legacy(
    engine: AsyncEngine, legacy: Callable[[_Json], _Json], *, submission: bool
) -> None:
    """Store every plan `engine`'s conversations hold, in turn states and
    `run_plans`, and each run's submission when `submission`, in the earlier
    writer's form `legacy` gives, each column written as its writer writes it."""
    async with engine.begin() as conn:
        for cursor, state in (
            await conn.execute(text("SELECT id, state::text FROM turn_cursors"))
        ).all():
            held = json.loads(state)
            for key in ("plan", PLAN_STATE_KEY):
                if isinstance(held.get(key), str):
                    plan = legacy(json.loads(held[key]))
                    held[key] = json.dumps(plan, separators=(",", ":"), ensure_ascii=False)
            await conn.execute(
                text("UPDATE turn_cursors SET state = CAST(:state AS json) WHERE id = :id"),
                {"state": to_json_param(held), "id": cursor},
            )
        for pk, revision, plan in (
            await conn.execute(text("SELECT conversation, revision, plan FROM run_plans"))
        ).all():
            await conn.execute(
                text(
                    "UPDATE run_plans SET plan = CAST(:plan AS jsonb) "
                    "WHERE conversation = :pk AND revision = :revision"
                ),
                {
                    "plan": json.dumps(json.dumps(legacy(json.loads(plan)))),
                    "pk": pk,
                    "revision": revision,
                },
            )
        if submission:
            for pk, run_id, held in (
                await conn.execute(text("SELECT conversation, run_id, submission FROM runs"))
            ).all():
                await conn.execute(
                    text(
                        "UPDATE runs SET submission = CAST(:submission AS jsonb) "
                        "WHERE conversation = :pk AND run_id = :run_id"
                    ),
                    {"submission": json.dumps(legacy(held)), "pk": pk, "run_id": run_id},
                )
