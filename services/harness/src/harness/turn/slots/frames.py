"""The frame ids, plan-step refs and store refs of the frames a turn has."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple

from dfo_frame_grammar.grammar import STAT_VAR_COLUMN

from harness.pipeline.window_copy import EDIT_ARG
from harness.plan.model.plan import plan_revision
from harness.plan.state.held_plan import load_plan
from harness.plan.state.latest_years import fetched_latest_years, result_latest_years
from harness.plan.state.plan_slots import windowed_origins
from harness.plan.state.slot import SessionState
from harness.turn.slots.keys import (
    FRAME_PLAN_REVISION,
    FRAME_PLAN_STEP,
    ORCHESTRATOR_CALLS_SLOT,
    ORCHESTRATOR_FRAMES_KEY,
    ORCHESTRATOR_FRAMES_SLOT,
    PLAN_MEMBERS,
)
from harness.turn.store import FrameKey, FrameKeys


def frame_id_for(ref: dict[str, Any]) -> str:
    """An id from the reference, so that a frame registered again gets the same id."""
    digest = hashlib.sha1(json.dumps(ref, sort_keys=True).encode()).hexdigest()
    return f"f{digest[:6]}"


type DescribedFrame = tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]


class PlanStepRef(NamedTuple):
    """A plan step. A replan reuses step ids and a new plan line counts its versions from 1 again,
    so the revision names the plan.
    """

    revision: str
    step_id: str


def plan_step_ref(revision: object, step_id: object) -> PlanStepRef | None:
    """`None` unless both are non-empty strings."""
    if isinstance(revision, str) and revision and isinstance(step_id, str) and step_id:
        return PlanStepRef(revision, step_id)
    return None


def register_frames(
    state: SessionState,
    described: Sequence[DescribedFrame],
    *,
    fetch_args: dict[str, Any] | None = None,
    wholes: Mapping[str, str] | None = None,
    left_out: Mapping[str, str] | None = None,
    changes: Mapping[str, str] | None = None,
    plan_steps: Mapping[str, PlanStepRef] | None = None,
    years_asked: bool = False,
    held_values: Mapping[str, Mapping[str, str]] | None = None,
    part: str | None = None,
) -> list[dict[str, Any]]:
    """Add each (frame ref, `describe_frame` view, store ref) to the turn's frames, and return the
    entries as the orchestrator reads them.

    Each registration writes the entry whole, so a frame a `fetch` registers again has no plan step
    and no `change_of`. A new frame id clears the count of calls that drew nothing, so that a chart
    of it is not refused for earlier calls.

    Synchronous, so that no other tool call runs between the read of the frames and the writes.
    """
    frames = dict(ORCHESTRATOR_FRAMES_SLOT.read(state))
    added = False
    entries = []
    for ref, view, store_ref in described:
        frame_id = frame_id_for(ref)
        added = added or frame_id not in frames
        frames[frame_id] = {"ref": ref, "view": view}
        if store_ref is not None:
            frames[frame_id]["store_ref"] = store_ref
        if fetch_args is not None:
            frames[frame_id]["fetch_args"] = fetch_args
        if part is not None:
            frames[frame_id]["part"] = part
        if wholes and frame_id in wholes:
            frames[frame_id]["whole"] = wholes[frame_id]
        if left_out and frame_id in left_out:
            frames[frame_id]["left_out"] = left_out[frame_id]
        if changes and frame_id in changes:
            frames[frame_id]["change_of"] = changes[frame_id]
        if plan_steps and frame_id in plan_steps:
            frames[frame_id][FRAME_PLAN_STEP] = plan_steps[frame_id].step_id
            frames[frame_id][FRAME_PLAN_REVISION] = plan_steps[frame_id].revision
        step = (plan_steps or {}).get(frame_id)
        if held_values and (renamed := held_values.get(frame_id)):
            frames[frame_id]["held_values"] = dict(renamed)
        if years_asked or step is not None:
            frames[frame_id]["years_asked"] = True
        if (years := _latest_years(state, step=step, fetch_args=fetch_args)) is not None:
            frames[frame_id]["latest_years"] = years
        entry = {"frame": frame_id, "view": view}
        if left_out and frame_id in left_out:
            entry["title_adds"] = left_out[frame_id]
        entries.append(entry)
    ORCHESTRATOR_FRAMES_SLOT.write(state, frames)
    calls = ORCHESTRATOR_CALLS_SLOT.read(state)
    if added and calls.get("make_charts_failed"):
        ORCHESTRATOR_CALLS_SLOT.write(
            state, {tool: count for tool, count in calls.items() if tool != "make_charts_failed"}
        )
    return entries


def _latest_years(
    state: SessionState, *, step: PlanStepRef | None, fetch_args: Mapping[str, Any] | None
) -> int | None:
    """How many latest years the plan counts for a frame: the result of its step `step`, or a read
    of its dataset with no last year.
    """
    edit = ((fetch_args or {}).get(EDIT_ARG) or {}).get("set") or {}
    window = edit.get("window") or {}
    first_year = window.get("from") if window.get("to") is None else None
    if (step is None and first_year is None) or (plan := load_plan(state)) is None:
        return None
    if step is not None:
        ran = plan_revision(plan) == step.revision
        return result_latest_years(plan, step.step_id) if ran else None
    assert first_year is not None
    return fetched_latest_years(
        plan,
        spec_id=str((fetch_args or {}).get("spec_id")),
        first_year=int(first_year),
        origins=windowed_origins(state),
    )


def named_as(value: Any, series: str, part: str) -> Any:
    """`value` with every mention of `series` naming `part`, the spec_id the model fetched: no
    surface the model reads names a default's series.
    """
    if series == part:
        return value
    if isinstance(value, str):
        return value.replace(series, part)
    if isinstance(value, Mapping):
        return {key: named_as(item, series, part) for key, item in value.items()}
    if isinstance(value, list):
        return [named_as(item, series, part) for item in value]
    return value


def variables_numbered(view: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """`view` with its variables named `variable 1`, `variable 2` and so on, and each name's value
    in the rows. A variable's id is long or a hash, and a model that copies one can mistype it.
    Where there are several, one with no label is labelled by its id, which alone tells it apart.
    """
    dimensions = view.get("dimensions") or []
    held = [str(value) for dim in dimensions if _of_variables(dim) for value in dim["values"]]
    if not held:
        return dict(view), {}
    names = {value: f"variable {at}" for at, value in enumerate(held, 1)}
    numbered = {
        **view,
        "dimensions": [
            {**dim, "values": list(names.values())} if _of_variables(dim) else dim
            for dim in dimensions
        ],
    }
    unlabelled = {value: value for value in held} if len(held) > 1 else {}
    if labels := unlabelled | (view.get("labels") or {}):
        numbered["labels"] = {names.get(value, value): label for value, label in labels.items()}
    return numbered, {name: value for value, name in names.items()}


def _of_variables(dim: Any) -> bool:
    return isinstance(dim, Mapping) and dim.get("name") == STAT_VAR_COLUMN and bool(dim["values"])


def select_as_held(select: Any, view: Mapping[str, Any], entry: Mapping[str, Any]) -> Any:
    """A chart's `select` with the values of the frame's rows. A blank variable takes the frame's
    only one.
    """
    held = value_as_held(select, entry)
    if not isinstance(held, dict) or held.get(STAT_VAR_COLUMN, True):
        return held
    only = [
        dim["values"][0]
        for dim in view.get("dimensions") or []
        if _of_variables(dim) and dim.get("total_count", 1) == len(dim["values"]) == 1
    ]
    return {**held, STAT_VAR_COLUMN: only[0]} if only else held


def value_as_held(value: Any, entry: Mapping[str, Any]) -> Any:
    """`value`, named as the view names it, with the values of the frame's rows."""
    if isinstance(value, Mapping):
        return {key: value_as_held(item, entry) for key, item in value.items()}
    if isinstance(value, list):
        return [value_as_held(item, entry) for item in value]
    held = entry.get("held_values") or {}
    return held.get(value, value) if isinstance(value, str) else value


def frame_as_held(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    if not entry.get("held_values"):
        return entry
    view = entry["view"]
    return {**entry, "view": {**view, "dimensions": value_as_held(view["dimensions"], entry)}}


def as_named_to_model(value: Any, entry: Mapping[str, Any]) -> Any:
    """The inverse of `value_as_held`."""
    names = entry.get("held_values") or {}
    # The longest first, since one variable's id can start another's.
    for shown, held in sorted(names.items(), key=lambda pair: len(pair[1]), reverse=True):
        value = named_as(value, held, shown)
    return value


def frame_plan_ref(entry: Mapping[str, Any]) -> PlanStepRef | None:
    """`None` for a frame registered outside a plan's hand-back."""
    return plan_step_ref(entry.get(FRAME_PLAN_REVISION), entry.get(FRAME_PLAN_STEP))


def forget_plan_steps(state: SessionState, frame_ids: Iterable[str]) -> None:
    """Drop the plan step of frames given again outside a plan, as by a repeated `fetch`."""
    frames = ORCHESTRATOR_FRAMES_SLOT.read(state)
    marked = [
        f
        for f in frame_ids
        if isinstance(frames.get(f), Mapping) and not PLAN_MEMBERS.isdisjoint(frames[f])
    ]
    if not marked:
        return
    ORCHESTRATOR_FRAMES_SLOT.write(
        state,
        {
            **frames,
            **{
                frame_id: {k: v for k, v in frames[frame_id].items() if k not in PLAN_MEMBERS}
                for frame_id in marked
            },
        },
    )


def stated_store_ref(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    """The store pair of `entry`, `None` when it is missing or incomplete."""
    store_ref = entry.get("store_ref")
    if (
        isinstance(store_ref, Mapping)
        and store_ref.get("spec_id") is not None
        and store_ref.get("content_version") is not None
    ):
        return dict(store_ref)
    return None


def frame_store_ref(entry: Mapping[str, Any]) -> dict[str, Any]:
    """The pair to open the materialisation store with for `entry`."""
    return stated_store_ref(entry) or entry["ref"]


def frame_store_keys(state: Mapping[str, Any]) -> FrameKeys:
    """The lineage store keys of the turn's frames. What cannot be read is described in
    `FrameKeys.skipped`, for the caller to report.
    """
    frames = state.get(ORCHESTRATOR_FRAMES_KEY) or {}
    if not isinstance(frames, Mapping):
        return FrameKeys(keys=[], skipped=[], container=type(frames).__name__)
    keys: dict[FrameKey, None] = {}
    skipped: list[str] = []
    for frame_id, entry in frames.items():
        if not isinstance(entry, Mapping):
            skipped.append(f"{frame_id}:{type(entry).__name__}")
            continue
        for ref in (entry.get("ref"), entry.get("store_ref")):
            if isinstance(ref, Mapping):
                spec_id, content_version = ref.get("spec_id"), ref.get("content_version")
                if isinstance(spec_id, str) and isinstance(content_version, str):
                    keys[(spec_id, content_version)] = None
    return FrameKeys(keys=list(keys), skipped=skipped)
