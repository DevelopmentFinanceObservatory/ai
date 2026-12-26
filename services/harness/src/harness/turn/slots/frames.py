"""Turn frame register: the frame ids, plan-step refs and store refs of the frames a turn holds."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple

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
        if wholes and frame_id in wholes:
            frames[frame_id]["whole"] = wholes[frame_id]
        if left_out and frame_id in left_out:
            frames[frame_id]["left_out"] = left_out[frame_id]
        if changes and frame_id in changes:
            frames[frame_id]["change_of"] = changes[frame_id]
        if plan_steps and frame_id in plan_steps:
            frames[frame_id][FRAME_PLAN_STEP] = plan_steps[frame_id].step_id
            frames[frame_id][FRAME_PLAN_REVISION] = plan_steps[frame_id].revision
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
