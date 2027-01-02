"""A share whose sides read one open-provider dataset both for one party and across every
party, admitted and translated over a recorded planner entry whose definitions keep the
group totals of their parties (`with_party_totals_kept`)."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

from evals.planner_entry import entry, recordings, validate
from harness.pipeline.translation.discovery.log import load_log
from harness.plan.model.requirements import PartyTotalsCopy
from harness.plan.state.held_plan import load_plan

from ...support.pipeline.dataset_copies import (
    CopyingSurface,
    CopyingTranslation,
    with_party_totals_kept,
)

_TASK = "share-saudi-arabia-of-all-donors-oda-2022"
# The DAC1 grant equivalents the task's second search answered, leaving the provider open.
_ALL_DONORS = "spec_1c99f0124604f2728f1e0c9141200a02"


async def test_a_named_side_reads_the_pin_and_the_whole_reads_the_copy_through_translation() -> (
    None
):
    """Admission copies the requirement for the denominator, which reads every provider,
    and pins the copy to route 5's dataset leaving group totals out. The numerator,
    naming Saudi Arabia, keeps the pin. Translation's discovery reads each requirement
    from its own pin."""
    entry.quiet_logs()
    task = next(task for task in recordings.load_tasks() if task.id == _TASK)
    recording = with_party_totals_kept(recordings.load_recording(_TASK))
    (payload, *_) = validate.task_payloads(task)
    body: dict[str, Any] = json.loads(json.dumps(payload.body))
    (whole,) = [r for r in body["evidence_requirements"] if r["id"] == "oda_all_donors"]
    whole.pop("across")
    whole["source_spec_id"] = _ALL_DONORS
    whole["entities"] = [
        {"name": "Saudi Arabia", "role": "donor"},
        {"name": "United States", "role": "donor"},
    ]
    body["evidence_requirements"] = [
        whole,
        {
            "kind": "share_of",
            "id": "saudi_share",
            "decision_ids": [],
            "numerator": {"input_id": "oda_all_donors", "entity": "Saudi Arabia"},
            "denominator": {"input_id": "oda_all_donors"},
            "over": ["donor"],
        },
    ]
    surface = CopyingSurface(recording)
    translation = CopyingTranslation(
        recording.get("translation") or {}, surface=surface, schemas=await validate.tool_schemas()
    )

    run = await validate.accepted_run(
        task, recording, dataclasses.replace(payload, body=body), translation, surface=surface
    )

    plan = load_plan(run.state)
    assert plan is not None, run.calls[-1]["response"]
    assert plan.party_copies == (
        PartyTotalsCopy(copy_id="oda_all_donors_parties", origin_id="oda_all_donors"),
    )
    (copy_id,) = surface.copies
    pins = {r.id: getattr(r, "source_spec_id", None) for r in plan.evidence_requirements}
    assert pins == {
        "oda_all_donors": _ALL_DONORS,
        "oda_all_donors_parties": copy_id,
        "saudi_share": None,
    }
    share = plan.requirement("saudi_share")
    assert share.numerator.input_id == "oda_all_donors"  # type: ignore[union-attr]
    assert share.denominator.input_id == "oda_all_donors_parties"  # type: ignore[union-attr]
    pinned = {
        record.requirement_id: record.spec_ids
        for record in load_log(run.state).records
        if record.tool == "pin"
    }
    assert pinned == {"oda_all_donors": (_ALL_DONORS,), "oda_all_donors_parties": (copy_id,)}
