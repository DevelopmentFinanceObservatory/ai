"""Turn frame register: the frame ids, plan-step refs and store refs of the frames a turn holds."""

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
    """The short id the orchestrator knows a frame by, from its reference, so
    the same frame gets the same id however many times it is registered."""
    digest = hashlib.sha1(json.dumps(ref, sort_keys=True).encode()).hexdigest()
    return f"f{digest[:6]}"


type DescribedFrame = tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]


class PlanStepRef(NamedTuple):
    """A plan step: the revision of the plan it ran in
    (`harness.plan.model.plan.plan_revision`) and its id. A replan reuses step ids and
    a new plan line counts its versions from 1 again, so the revision names
    the plan where the step id alone does not."""

    revision: str
    step_id: str


def plan_step_ref(revision: object, step_id: object) -> PlanStepRef | None:
    """The plan step `step_id` of the plan of `revision`, or None unless both
    are non-empty strings: an entry stored without the plan's revision names
    no step."""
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
    """Add each (frame ref, `describe_frame` view, store ref) to the frames in
    `state` (`ORCHESTRATOR_FRAMES_KEY`) under its id, and return the entries
    as the orchestrator reads them.

    The frame ref is the pair the frame is described and drawn by; the store
    ref is the pair the materialisation store holds it under, kept as the
    entry's `store_ref`. It is None for a frame whose executor states no
    store pair. The entry then carries no `store_ref` and is read by its
    frame ref (`frame_store_ref`). `fetch_args` are the arguments of the
    `fetch` that retrieved the frames, kept on each entry: `make_charts` asks
    them again for the members' kinds of a frame whose entry states no complete
    store pair (`stated_store_ref`), which names no mint record to read them from.
    `part` is the spec_id the model fetched, kept as the entry's `part`: `make_charts` hands
    it the card it draws on the frame, whatever series or copy served the figures.
    `wholes` maps the id of a frame holding shares to the whole they divide
    by (`harness.cards.plan_card.populations.share_wholes`), kept as the entry's `whole`,
    which `make_charts` states in the card's title. `left_out` maps the id of a
    frame whose values leave members out to who they leave out
    (`harness.cards.plan_card.populations.left_out_clauses`), kept as the entry's
    `left_out`, which the title states too, and returned as `title_adds`, so the model
    writes a title that leaves it unsaid. `changes` maps the id of a
    frame holding the change of another frame to that frame's id
    (`harness.cards.plan_card.display.change_inputs`), kept as the entry's `change_of`: a
    stat card `make_charts` draws on that other frame then states no change of
    its own. `plan_steps` maps the id
    of a frame a plan's final step returned to that step, kept as the
    entry's `FRAME_PLAN_STEP` and `FRAME_PLAN_REVISION`, which `make_charts`
    hands the card it draws on the frame (`frame_plan_ref`). The entry is
    stored with the turn's state, so a card drawn after a replan carries the
    frame forward, or after a restart, names the plan step it came from.
    An entry whose rows are the latest years a plan counts keeps how many, as its
    `latest_years` (`_latest_years`), which `make_charts` draws.
    An entry read for stated years, which `years_asked` says of a `fetch`'s frames and
    every plan step's result is, keeps it as its `years_asked`, and `make_charts`
    tells the model of those a bar chart leaves out.
    `held_values` maps the id of a frame to the variables its view names by number, each
    name to the value the frame's rows hold (`variables_numbered`), kept as the entry's
    `held_values`, by which `make_charts` reads and writes the frame (`frame_as_held`).
    Each registration writes the entry whole, so a frame a `fetch` registers
    again carries no plan step and no `change_of`.

    A frame id the frames did not hold clears the turn's count of calls that
    drew nothing (`make_charts_failed`), so a chart of a frame that arrived
    after those calls is not refused for them. Synchronous, so no other tool
    call runs between the read of the frames and the writes.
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
    """How many latest years the plan `state` holds counts for a frame: those of the plan's
    step `step` it is the result of, or those the plan reads of the dataset `fetch_args`
    fetched from the first of them on, with no last year. `None` for any other frame."""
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
    """`value`, part of a tool's result, with every mention of `series`, the spec_id
    `get_data` was called with, naming `part`, the spec_id the model fetched: no surface
    the model reads names a default's series."""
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
    """`view`, a frame's as described, naming each variable it lists `variable 1`,
    `variable 2` and so on, in its `labels` too, and each such name with the value the
    frame's rows hold. A variable's own id is long, or a hash, and a model that copies one
    into a chart can mistype it. Where it lists several, one with no label is labelled by its
    id, which alone tells it from the others."""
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
    """Whether `dim`, a dimension of a frame's view, lists its variables."""
    return isinstance(dim, Mapping) and dim.get("name") == STAT_VAR_COLUMN and bool(dim["values"])


def select_as_held(select: Any, view: Mapping[str, Any], entry: Mapping[str, Any]) -> Any:
    """`select`, a chart's on the frame of `entry`, naming its values as the frame's rows hold
    them (`value_as_held`), as `view` does (`frame_as_held`). One that leaves its variable
    blank draws the one of a frame that holds one."""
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
    """`value`, a dimension value or a list or mapping of them as the view of `entry`, an
    entry of `ORCHESTRATOR_FRAMES_KEY`, names them, as the frame's rows hold them
    (`held_values`)."""
    if isinstance(value, Mapping):
        return {key: value_as_held(item, entry) for key, item in value.items()}
    if isinstance(value, list):
        return [value_as_held(item, entry) for item in value]
    held = entry.get("held_values") or {}
    return held.get(value, value) if isinstance(value, str) else value


def frame_as_held(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    """`entry`, an entry of `ORCHESTRATOR_FRAMES_KEY`, its view naming each dimension
    value as the frame's rows hold it, so a select of one matches them."""
    if not entry.get("held_values"):
        return entry
    view = entry["view"]
    return {**entry, "view": {**view, "dimensions": value_as_held(view["dimensions"], entry)}}


def as_named_to_model(value: Any, entry: Mapping[str, Any]) -> Any:
    """`value`, part of a tool's result about the frame of `entry`, naming its dimension
    values as the view the model read does, the inverse of `value_as_held`."""
    names = entry.get("held_values") or {}
    # The longest first, since one variable's id can start another's.
    for shown, held in sorted(names.items(), key=lambda pair: len(pair[1]), reverse=True):
        value = named_as(value, held, shown)
    return value


def frame_plan_ref(entry: Mapping[str, Any]) -> PlanStepRef | None:
    """The plan step whose result `entry`, an entry of
    `ORCHESTRATOR_FRAMES_KEY`, was registered as (`register_frames`), or None
    for a frame registered outside a plan's hand-back."""
    return plan_step_ref(entry.get(FRAME_PLAN_REVISION), entry.get(FRAME_PLAN_STEP))


def forget_plan_steps(state: SessionState, frame_ids: Iterable[str]) -> None:
    """Drop the plan step from the entries of `frame_ids` in `state`
    (`ORCHESTRATOR_FRAMES_KEY`), for frames handed out again outside a plan,
    as a `fetch` the turn already made gives its frames back."""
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
    """The store pair `entry`, an entry of `ORCHESTRATOR_FRAMES_KEY`, states, None
    when it states none or one with a member missing."""
    store_ref = entry.get("store_ref")
    if (
        isinstance(store_ref, Mapping)
        and store_ref.get("spec_id") is not None
        and store_ref.get("content_version") is not None
    ):
        return dict(store_ref)
    return None


def frame_store_ref(entry: Mapping[str, Any]) -> dict[str, Any]:
    """The pair to open the materialisation store with for `entry`, an entry
    of `ORCHESTRATOR_FRAMES_KEY`: its `store_ref`, or its `ref` when the
    entry states no store pair or one with a member missing (`stated_store_ref`)."""
    return stated_store_ref(entry) or entry["ref"]


def frame_store_keys(state: Mapping[str, Any]) -> FrameKeys:
    """The lineage store keys of the frames in `state`
    (`ORCHESTRATOR_FRAMES_KEY`): each entry's `ref` and `store_ref`, in order
    and each once, which the turn store keeps the lineage of
    (`harness.turn.store.FrameLineage`). A pair with a member missing names
    no key, and so does a frames value or entry that is not a mapping, which
    `FrameKeys.skipped` describes for the caller to report."""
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
