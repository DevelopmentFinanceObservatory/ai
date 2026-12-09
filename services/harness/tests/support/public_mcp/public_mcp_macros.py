"""Move facts, a recording executor and dfo-apis stand-ins for the `run_steps` macro tests."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from common.apis.move_facts import MoveFacts
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_verdict import RecordVerdict
from harness.public_mcp.ops.executor import OpResult
from harness.public_mcp.tools.steps.run import FrameNotHeld
from mcp.types import TextContent

ETH = {"spec_id": "spec_" + "7" * 32, "content_version": "cv_" + "7" * 32}
PROVIDER = "financingProvider"
RECIPIENT = "financingRecipient"


def stated_move_facts(
    *,
    additive: bool | None = True,
    checked: bool = True,
    sum_all: str | None = None,
    sum_over: str | None = None,
    roles: tuple[tuple[str, int], ...] = ((PROVIDER, 30), (RECIPIENT, 1)),
    stat_vars: int = 1,
    periods: tuple[int, str, str] = (9, "2015", "2023"),
    rank_code: str | None = None,
    growth_code: str | None = None,
    growth: bool = True,
    changes: tuple[str, ...] = ("relative",),
    windowed: bool = True,
) -> MoveFacts:
    """Move facts as dfo-apis states them, with the calls the engine states: a `rank`
    per role summing only when `additive` and refusing `rank_code`, and, with `growth`,
    one `growth` a change in `changes` over every role holding more than one value
    refusing `growth_code`.
    Unless `windowed`, the rank states no window, as over a frame of one span."""
    count, first, last = periods
    rank_sum = {"aggregation": "sum"} if additive else {}
    window = {"window_start": last, "window_end": last} if windowed else {}
    calls = [
        {
            "verb": "rank",
            "arguments": {"rank_by": [column], **rank_sum, **window},
            "code": rank_code,
        }
        for column, _ in roles
    ]
    if growth:
        calls.extend(
            {
                "verb": "growth",
                "arguments": {
                    "window_start": first,
                    "window_end": last,
                    "entity_by": [column for column, n in roles if n > 1],
                    "change": change,
                },
                "code": growth_code,
            }
            for change in changes
        )
    return MoveFacts.model_validate(
        {
            "version": 2,
            "checked": checked,
            "periods": {"count": count, "first": first, "last": last, "complete_through": last},
            "units": 1,
            "stat_vars": stat_vars,
            "facets_uniform": True,
            "composed_unit": False,
            "ordinal": False,
            "dimensionless": False,
            "additive_across_entities": additive,
            "sum_all": sum_all,
            "roles": [{"column": c, "count": n, "sum_over": sum_over} for c, n in roles],
            "calls": calls,
        }
    )


def facts_source(
    facts: MoveFacts | RecordVerdict | FrameNotHeld | None,
) -> Callable[[Mapping[str, str]], Any]:
    async def facts_of(frame: Mapping[str, str]) -> MoveFacts | RecordVerdict | FrameNotHeld | None:
        return facts

    return facts_of


def ops_frame(n: int) -> dict[str, str]:
    return {"spec_id": "ops_" + str(n) * 32, "content_version": "ocv_" + str(n) * 32}


class RecordingExecutor:
    """An executor answering each tool from `answers`, a frame each call otherwise, and
    recording every call it ran."""

    def __init__(self, answers: Mapping[str, Any] | None = None) -> None:
        self.answers = dict(answers or {})
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append((tool, dict(arguments)))
        answer = self.answers.get(tool)
        if isinstance(answer, list):
            answer = answer.pop(0)
        if isinstance(answer, OpResult):
            return answer
        if isinstance(answer, dict):
            # A view, sent as JSON text and as `structuredContent`, as `describe_frame`
            # sends one.
            text = json.dumps(answer)
            return OpResult(
                op=tool,
                content=[TextContent(type="text", text=text)],
                structured_content=answer,
                expansion=(tool,),
            )
        return OpResult(
            op=tool,
            content=[TextContent(type="text", text=f"{tool} digest")],
            frame_ref=ops_frame(len(self.calls)),
            expansion=(tool,),
        )

    def sent(self, tool: str) -> list[dict[str, Any]]:
        return [arguments for name, arguments in self.calls if name == tool]


# The facts that say a sum's values add up, as `oracle_runs` reads them.
_ADDS_UP: dict[str, Any] = {
    "units": 1,
    "stat_vars": 1,
    "facets_uniform": True,
    "composed_unit": False,
    "ordinal": False,
    "dimensionless": False,
    "additive_across_entities": True,
}


def _names_columns(value: object) -> bool:
    return isinstance(value, str) or (
        isinstance(value, list) and all(isinstance(column, str) for column in value)
    )


def _reads_true(value: object) -> bool:
    """Whether a JSON boolean fact is `true`."""
    return value is True


def oracle_runs(payload: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """The calls the raw facts `payload` state and that run, each as its verb and every
    argument but the frame, read with no code of `harness.public_mcp.ops.stated`.

    Facts the engine checked (`checked` absent or reading true) of version 2 state each `calls`
    entry of verb `rank` or `growth` whose `code` is null, a rank's `rank_by` naming its
    columns. Checked facts whose values add up (`_ADDS_UP`) state the sum per period
    when `sum_all` is null, and the sum per period of a role when its `sum_over` is null
    and every role entry is well formed."""
    if not _reads_true(payload.get("checked", True)):
        return []
    runs: list[tuple[str, dict[str, Any]]] = []
    version = payload.get("version")
    calls = payload.get("calls")
    if type(version) is int and version >= 2 and isinstance(calls, list):
        for entry in calls:
            if not isinstance(entry, dict) or "code" not in entry or entry["code"] is not None:
                continue
            verb, arguments = entry.get("verb"), entry.get("arguments")
            if verb not in ("rank", "growth") or not isinstance(arguments, dict):
                continue
            if verb == "rank" and not _names_columns(arguments.get("rank_by")):
                continue
            runs.append((verb, arguments))
    if any(
        type(payload.get(key)) is not type(value) or payload.get(key) != value
        for key, value in _ADDS_UP.items()
    ):
        return runs
    if "sum_all" in payload and payload["sum_all"] is None:
        runs.append(("aggregate", {"aggregation": "sum", "group_by": ["time_period"]}))
    roles = payload.get("roles")
    if isinstance(roles, list) and all(
        isinstance(role, dict)
        and isinstance(role.get("column"), str)
        and type(role.get("count")) is int
        for role in roles
    ):
        for role in roles:
            if "sum_over" in role and role["sum_over"] is None:
                grouping = [role["column"], "time_period"]
                runs.append(("aggregate", {"aggregation": "sum", "group_by": grouping}))
    return runs


# dfo-apis' answers as its conformance clauses C191 and C192 state them: the derived
# manifest states `move_facts`, null when no stored answer states any; the snapshot
# states each listed file's own `move_facts` on its `artifacts[]` entry, and the
# version's only when the files agree.
DIGEST = "sha256:" + "d" * 64
RENDERING = {"spec_id": ETH["spec_id"], "content_version": "cv_" + "a" * 32}


def snapshot_entry(digest: str, move_facts: MoveFacts | None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "artifact_digest": digest,
        "format": "parquet",
        "bundle": False,
        "layout": "frame",
    }
    if move_facts is not None:
        entry["move_facts"] = move_facts.model_dump(mode="json")
    return entry


def snapshot_body(
    entries: list[dict[str, Any]], move_facts: MoveFacts | None = None
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "definition": {"spec_id": ETH["spec_id"]},
        "content_version": ETH["content_version"],
        "artifacts": entries,
    }
    if move_facts is not None:
        body["move_facts"] = move_facts.model_dump(mode="json")
    return body


def apis_path(frame: Mapping[str, str], *, derived: bool = False) -> str:
    door = "/api/datasets/derived" if derived else "/api/datasets"
    return f"{door}/{frame['spec_id']}/{frame['content_version']}"


def rendering_record(frame: Mapping[str, str], digest: str | None) -> MintRecord:
    """The mint record of a rendering of `ETH`'s dataset version fetched with columns,
    read from the file `digest` names."""
    return MintRecord(
        frame=FrameRef.model_validate(frame),
        dataset=FrameRef.model_validate(ETH),
        options={"columns": ["financingProvider"]},
        artifact_digest=digest,
    )
