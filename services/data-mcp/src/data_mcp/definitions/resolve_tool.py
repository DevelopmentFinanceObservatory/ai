"""The `resolve_definition` tool: one stored dataset, edited on dfo-apis' route 5 and
described on route 4.

The harness calls it for each Search result a Studio turn starts from, and for a scope
choice it switches. A call with `scope_options`, `set` or `clear` posts the edit route 5
takes (`POST /v2/datasets`, `{base, options?, set?, clear?}`), with `spec_id` as its base
and `scope_options` as its `options`, and
dfo-apis stores the dataset the edit makes with no model call. The tool then describes
that dataset through the answer route (`POST /v2/search/resolve`, `{"base": id}`), which
makes no model call either, and returns its id and sentence, with the answer in `_meta`
under `SEARCH_ANSWER_META_KEY`. A call with none of the three describes `spec_id` as it
stands, since route 5 refuses an edit that changes nothing. dfo-apis writes the
definition row of every dataset id the answer names, so nothing is stored here.

A share's whole is route 5's `whole`, which the harness posts itself
(`harness.plan.search.dataset_edit.whole_answer`).
"""

from __future__ import annotations

from typing import Annotated, Any

from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from common.mcp.refusal import unparsed_detail
from common.service.call_limit import CallDeadline
from fastmcp.tools import ToolResult
from mcp.types import TextContent
from pydantic import Field

from data_mcp.definitions.writes import SPEC_ID_PATTERN
from data_mcp.refusals.refusal import ToolRefusal, to_tool_result
from data_mcp.search.answer_route import ask_answer, refusal_for_error
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.holder import get_client

TOOL = "resolve_definition"

DATASETS_ROUTE = "/v2/datasets"

# The wall-clock budget of one call, the edit and the describe together, and the read
# timeout of each. A describe reads the dataset's members, which may walk a family's whole
# subject set, so the read waits 95 s and the budget leaves room for the connect. The
# harness's `resolve_definition` call timeout (`harness.pipeline.surface.capabilities`)
# sits above the budget.
RESOLVE_READ_TIMEOUT_S = 95.0
RESOLVE_CALL_BUDGET_S = 100.0

# Route 5's scope option ids (`Edit.options`): an axis and its option, such as
# `provider:inclusive` or `measure_basis:gross`.
OPTION_PATTERN = r"^(sector|region|measure_basis|provider|donor|recipient):[A-Za-z0-9_+]+$"
# Route 5's clear paths (`EditClear`): `roles.<role>`, `open_roles.<role>` or `facets.<axis>`.
CLEAR_PATTERN = r"^(roles|open_roles|facets)\.[A-Za-z0-9_]+$"

# Route 5's body members the tool names otherwise; `set` and `clear` keep their names.
_ARGUMENT_OF_EDIT_MEMBER = {"base": "spec_id", "options": "scope_options"}


def edit_request(
    *,
    spec_id: str,
    options: list[str] | None = None,
    set: dict[str, Any] | None = None,
    clear: list[str] | None = None,
) -> dict[str, Any] | None:
    """Route 5's edit body of `spec_id` under `options`, `set` and `clear`, each member
    present when given, or `None` when none is given."""
    body: dict[str, Any] = {"base": spec_id}
    if options:
        body["options"] = list(options)
    if set:
        body["set"] = dict(set)
    if clear:
        body["clear"] = list(clear)
    return body if len(body) > 1 else None


def argument_pointer_of(pointer: str) -> str:
    """A pointer into route 5's edit body as a pointer into the tool's arguments:
    `/base` is `/spec_id`, `/options/0` is `/scope_options/0`, and `set` and `clear`
    keep their names."""
    steps = pointer.split("/")
    if len(steps) >= 2:
        steps[1] = _ARGUMENT_OF_EDIT_MEMBER.get(steps[1], steps[1])
    return "/".join(steps)


async def resolve_definition(
    spec_id: Annotated[
        str,
        Field(
            pattern=SPEC_ID_PATTERN,
            description="The dataset to edit or describe, a dataset id as Search serves it.",
        ),
    ],
    scope_options: Annotated[
        list[Annotated[str, Field(pattern=OPTION_PATTERN, max_length=128)]] | None,
        Field(
            description=(
                "Scope option ids to switch on, at most one per axis, such as "
                "provider:inclusive or measure_basis:gross: the `id` of a scope "
                "alternative Search lists. Every axis not named keeps the option the "
                "dataset has."
            ),
            min_length=1,
            max_length=6,
        ),
    ] = None,
    set: Annotated[
        dict[str, Any] | None,
        Field(
            description=(
                "Definition members to set once `scope_options` apply: `roles` and `facets` "
                "merge by key, `window`, `unit` and `open_roles` are replaced whole, and "
                "`shape` may change its slots but not its measure."
            )
        ),
    ] = None,
    clear: Annotated[
        list[Annotated[str, Field(pattern=CLEAR_PATTERN)]] | None,
        Field(
            description=(
                "Paths to return to unstated: roles.<role>, open_roles.<role> or "
                "facets.<axis>, such as roles.recipient."
            ),
            min_length=1,
        ),
    ] = None,
) -> ToolResult:
    """Edit a stored dataset on dfo-apis and describe the dataset the edit stores, with no model call.

    With `scope_options`, `set` or `clear`, dfo-apis stores the dataset `spec_id` makes under
    them and the tool describes it; with none, the tool describes `spec_id` as it
    stands. An option the dataset's axes do not offer, or one that cannot serve,
    refuses `upstream_error` under dfo-apis' code (`requested_option_unavailable`,
    `conflicting_requested_options`), its `fix` carrying dfo-apis' `cause` and
    `alternatives`. A `set` that changes the measure refuses `edit_changes_shape` the
    same way.

    Returns:
        The described dataset's id as `spec_id`, its `sentence` and the answer part's
        `status` as structured content, and the answer in `_meta`.
    """
    deadline = CallDeadline.after(RESOLVE_CALL_BUDGET_S)
    dataset = spec_id
    body = edit_request(spec_id=spec_id, options=scope_options, set=set, clear=clear)
    if body is not None:
        stored = await _post_edit(body, deadline=deadline)
        if isinstance(stored, ToolResult):
            return stored
        dataset = stored
    answer = await ask_answer(
        {"base": dataset},
        budget_s=max(deadline.remaining(), 0.0),
        read_timeout_s=RESOLVE_READ_TIMEOUT_S,
        tool=TOOL,
    )
    if isinstance(answer, ToolResult):
        return answer
    part = answer["parts"][0] if answer["parts"] else {}
    status = part.get("status") if isinstance(part, dict) else None
    sentence = part.get("sentence") if isinstance(part, dict) else None
    text = f"{dataset}: {sentence}" if sentence else f"{dataset} is described {status}."
    return ToolResult(
        content=[TextContent(type="text", text=text)],
        structured_content={"spec_id": dataset, "sentence": sentence, "status": status},
        meta={SEARCH_ANSWER_META_KEY: answer},
    )


async def _post_edit(body: dict[str, Any], *, deadline: CallDeadline) -> str | ToolResult:
    """The id of the dataset route 5 stores for the edit `body`, or the refusal
    `ToolResult` the tool returns in its place."""
    try:
        response = await get_client().request(
            "POST",
            DATASETS_ROUTE,
            route=DATASETS_ROUTE,
            json=body,
            timeout=RESOLVE_READ_TIMEOUT_S,
            deadline=deadline,
        )
    except UpstreamError as exc:
        return to_tool_result(
            refusal_for_error(
                exc, route=("POST", DATASETS_ROUTE), tool=TOOL, pointer_of=argument_pointer_of
            )
        )
    try:
        dataset = response.json()
    except ValueError as exc:
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(detail=unparsed_detail("stored dataset", exc))
        )
    stored = dataset.get("id") if isinstance(dataset, dict) else None
    if not isinstance(stored, str):
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(detail="the stored dataset names no id")
        )
    return stored
