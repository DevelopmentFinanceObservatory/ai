"""Each verb tool sends the op-spec `verbs.op_spec_of` builds, so the harness's
compiler, which reads a step's verb from `op_spec_of`, computes what the tool does.

`fixtures/verb_call_arguments.json` holds the argument sets this package's tests
pass to the verb tools, with each argument left at its default dropped, plus the
two-sided calls the compiler's tests write: an `on` pairing two columns with one, a
null `on`, and a `share_of` under each `operation`, and rolling calls with and
without an `anchor_key`. Beside each set it holds what the tool sends the runner:
the op-spec, or the refusal's code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from analysis_mcp.opspec.models import FilterOpSpec, GrowthOpSpec, RankOpSpec, with_anchor_key
from analysis_mcp.runner import verbs
from analysis_mcp.runner.verbs import op_spec_of
from fastmcp.tools import ToolResult
from pydantic import BaseModel, ValidationError

_CALLS: list[dict[str, Any]] = json.loads(
    (Path(__file__).parent.parent / "fixtures" / "verb_call_arguments.json").read_text()
)

# The module attribute each verb tool is registered from.
_HANDLERS = {"filter": "filter_verb"}


def _anchored(op: str, arguments: dict[str, Any]) -> BaseModel:
    built = op_spec_of(op, arguments)
    if isinstance(built, GrowthOpSpec | RankOpSpec | FilterOpSpec):
        return with_anchor_key(built, arguments.get("anchor_key"))
    return built


@pytest.mark.parametrize(
    "call", _CALLS, ids=[f"{call['op']}-{index}" for index, call in enumerate(_CALLS)]
)
async def test_a_verb_tool_sends_the_recorded_op_spec_and_op_spec_of_builds_it(
    monkeypatch: pytest.MonkeyPatch, call: dict[str, Any]
) -> None:
    op, arguments, recorded = call["op"], call["arguments"], call["sent"]
    sent: list[BaseModel] = []

    async def capture(op_spec: BaseModel, **_: object) -> ToolResult:
        sent.append(op_spec)
        return ToolResult(content="sent")

    monkeypatch.setattr(verbs, "run_on_runner", capture)
    bind = verbs.bind_arguments
    binds: list[str] = []

    def counted(op: str, /, *args: Any, **kwargs: Any) -> dict[str, Any]:
        binds.append(op)
        return bind(op, *args, **kwargs)

    monkeypatch.setattr(verbs, "bind_arguments", counted)

    result = await getattr(verbs, _HANDLERS.get(op, op))(**arguments)

    # The tool builds its op-spec from the arguments it bound once.
    assert binds == [op]

    if "refused" in recorded:
        assert sent == []
        assert result.structured_content is not None
        assert result.structured_content["code"] == recorded["refused"]
        if recorded["refused"] == "op_spec_invalid":
            with pytest.raises(ValidationError):
                _anchored(op, arguments)
        return
    assert [op_spec.model_dump(mode="json") for op_spec in sent] == [recorded["op_spec"]]
    assert _anchored(op, arguments).model_dump(mode="json") == recorded["op_spec"]


def test_the_calls_reach_every_verb_tool_and_both_forms_of_each_two_sided_one() -> None:
    forms = {(call["op"], call["arguments"].get("operation")) for call in _CALLS}

    assert {op for op, _ in forms} == set(verbs._OPS)
    assert {("compare", "sum"), ("compare", "difference"), ("share_of", "quotient")} <= forms
