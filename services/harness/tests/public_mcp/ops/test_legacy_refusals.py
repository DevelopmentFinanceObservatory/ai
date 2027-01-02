"""Coverage that exercises the rollback readers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import httpx2
from analysis_mcp.errors.refusal import to_tool_result as analysis_result
from analysis_mcp.runner.legacy.client import RUNNER_CODES, refusal_for
from harness.public_mcp.catalogue import (
    VERBS,
)
from harness.public_mcp.ops.answers import public_refusal
from harness.public_mcp.ops.executor import (
    verb_handler,
)
from harness.public_mcp.ops.refusals import (
    PUBLIC_REFUSALS,
)

from .test_refusals import (
    _Answering,
    _emitted,
)

_SERVICES = Path(__file__).resolve().parents[4]


def _recorded_runner_refusals() -> list[tuple[str, httpx2.Response]]:
    """Each refusal dfo-apis' runner answered in the recorded replies, with the verb
    the request ran."""
    found = []
    for path in sorted(_SERVICES.glob("*/tests/fixtures/runner_replies.json")):
        for key, reply in json.loads(path.read_text()).items():
            route, _, body = key.partition(" ")
            if route != "/api/datasets/analysis" or not isinstance(reply, Mapping):
                continue
            if reply.get("status", 200) < 400 or not isinstance(reply.get("body"), Mapping):
                continue
            verb = json.loads(body)["tree"]["verb"]
            found.append((verb, httpx2.Response(reply["status"], json=reply["body"])))
    return found


# The keys of each recorded runner refusal's `fix` its row does not carry: prose, the
# child's own argument names and pointers, and values a caller already holds.
_NOT_CARRIED = {
    "composed_unit_sum_unsupported": {"side", "verb"},
    "growth_gap_year": set(),
    "op_spec_invalid": {"detail"},
    "place_levels_mixed": set(),
    "quotient_of_side_unit_unsupported": {"reason", "side", "unit"},
    "role_ambiguous": {"parameter"},
    "snapshot_not_found": {"spec_id", "content_version", "latest"},
    "unit_heterogeneous": {"parameter", "disambiguation"},
    "coverage_insufficient": set(),
}


async def test_a_verb_carries_its_rows_data_of_each_recorded_runner_refusal() -> None:
    """Each data key a code's row names reaches the op's public refusal whole, labels
    with spaces in them included, and the keys of the recorded refusals it leaves out
    are the ones `_NOT_CARRIED` lists, so a new recorded key fails here until it is
    placed. A runner verb `/mcp` runs no op of, such as `quotient_of`, is served as
    `rank`: the op names the message, not the data."""
    recorded = _recorded_runner_refusals()
    left_out: dict[str, set[str]] = {}
    for verb, response in recorded:
        child = analysis_result(await refusal_for(response, refs_by_root={}))
        op = verb if verb in VERBS else "rank"
        served = public_refusal(await verb_handler(op)({}, _Answering(child)), name=op)
        child_fix = (child.structured_content or {})["fix"]
        code = (child.structured_content or {})["code"]
        public_fix = (served.refusal or {})["fix"]
        data = PUBLIC_REFUSALS[(op, code)].data
        # A place type column and its types cross as the levels they name, in nouns.
        worded = {"column", "types"} if "place_levels" in public_fix else set()
        for key in data:
            if key in child_fix and key not in worded:
                assert public_fix[key] == child_fix[key], (verb, key)
        left_out.setdefault(code, set()).update(set(child_fix) - set(data))

    assert len(recorded) >= 10
    assert left_out == _NOT_CARRIED


def test_rollback_codes_have_public_refusals() -> None:
    emitted = _emitted(RUNNER_CODES)
    assert "recipe_frozen" in emitted["growth"]
    assert (
        sorted(
            (tool, code)
            for tool, codes in emitted.items()
            for code in codes
            if (tool, code) not in PUBLIC_REFUSALS
        )
        == []
    )
