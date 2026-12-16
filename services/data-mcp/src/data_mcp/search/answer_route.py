"""`search` through dfo-apis' `/v2` answer route (`POST /v2/search/resolve`).

`data_mcp.search.tool.search` sends its parts here. `to_answer_request` writes the
route's `parts` body, one v2 part per `SearchPart`, member by member (`PART_MEMBERS`,
`ENTITY_MEMBERS`, `SOURCE_MEMBERS`). An entity's role word becomes the route's role
(`ROLE_WORDS`); a word outside that table has no v2 role, so its row goes without one,
as the v1 door reads it, and the digest carries v1's `role_text_not_recognised` warning on
that part (`unrecognised_role_warnings`). The conversation context (`SearchContext`) goes
as the route's `context`: the user's message and the carried scope entries, within the
limits the v1 door applies (`context_member`).

`ask_answer` posts the body for the buffered JSON answer, with the upstream client's
auth, timeouts and retries. A `/v2` problem is read off its body and refused as
`from_upstream_error` refuses a v1 problem of the same code, its `pointer` rebased onto
the tool's own arguments (`argument_pointer_of`).

`answer_result` renders the answer with `data_mcp.search.digest_v2.collect_v2` and the
digest's own `render`. Guide descriptions come from the Skills API list route, which does
not depend on the answer. dfo-apis writes a definition row for every dataset id the
answer names, so nothing is registered in data-mcp's definition store, and `get_data`
reads those ids through the `/v2` version routes (`data_mcp.get_data.version_path`).

The coverage line prints the served years ("data for 2000 to 2023") for a part whose
request named no closed range of years (`years_asked`), as the v1 digest does, and for a
part whose answer states a `year_unavailable` departure about the years. A closed range is
a `time` of the form `YYYY` or `YYYY to YYYY`; an open range, `latest`, or no `time` names
the served years, as v1's digest names them beside any ask but a closed range.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from common.apis.errors import absent_route_group, route_group_absent_detail
from common.mcp.meta_keys import (
    SEARCH_ANSWER_META_KEY,
    SEARCH_SKILL_DESCRIPTIONS_META_KEY,
    SEARCH_YEARS_ASKED_META_KEY,
)
from common.mcp.refusal import unparsed_detail
from common.mcp.warning_audience import for_model
from common.service.call_limit import CallDeadline
from fastmcp.tools import ToolResult

from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error, to_tool_result
from data_mcp.search.answer import CANDIDATE_CAP, NEAREST_REAL_CAP
from data_mcp.search.digest import render
from data_mcp.search.digest_v2 import collect_v2, part_refused
from data_mcp.search.scope import MAX_CARRIED_ENTRIES, MAX_USER_MESSAGE_CHARS
from data_mcp.skills.client import SkillReadRefused, fetch_skill_list
from data_mcp.upstream.errors import UpstreamError, UpstreamTransportError
from data_mcp.upstream.holder import get_client

if TYPE_CHECKING:
    from pydantic import BaseModel

    from data_mcp.search.tool import SearchContext, SearchEntity, SearchPart, SearchSource

logger = logging.getLogger(__name__)

ROLE_TEXT_NOT_RECOGNISED = "role_text_not_recognised"

ANSWER_ROUTE = "/v2/search/resolve"

PART_MEMBERS: Mapping[str, str] = {
    "variable": "text",
    "entities": "entities",
    "time": "time",
    "unit": "unit",
    "open_roles": "open_roles",
    "sources": "sources",
    "source_code": "code",
    "separate": "separate",
}
"""Every `SearchPart` field and the v2 part member that carries it."""

ENTITY_MEMBERS: Mapping[str, str] = {
    "text": "text",
    "role": "role",
    "members": "members",
    "name": "name",
    "dcid": "node",
}
"""Every `SearchEntity` field and the v2 entity row member that carries it."""

SOURCE_MEMBERS: Mapping[str, str] = {"text": "text", "ref": "node", "exclude": "exclude"}
"""Every `SearchSource` field and the v2 source row member that carries it."""

ROLE_WORDS: Mapping[str, str] = {
    **dict.fromkeys(
        (
            "from",
            "origin",
            "donor",
            "provider",
            "funder",
            "source",
            "exporter",
            "financingprovider",
            "financingextender",
        ),
        "provider",
    ),
    **dict.fromkeys(
        (
            "to",
            "recipient",
            "beneficiary",
            "destination",
            "importer",
            "target",
            "financingrecipient",
        ),
        "recipient",
    ),
    "creditor": "creditor",
    "lender": "creditor",
    "debtor": "debtor",
    "borrower": "debtor",
}
"""The role words of dfo-apis' parsed door (`ROLE_TEXT_AXES` there), casefolded, and the v2
role each states: a debt party as itself, any other word as its flow side."""

# The tool argument each v2 part member is written from, the inverse of the tables above.
_ARGUMENT_OF_PART_MEMBER = {member: field for field, member in PART_MEMBERS.items()}
_ARGUMENT_OF_ROW_MEMBER = {
    "entities": {member: field for field, member in ENTITY_MEMBERS.items()},
    "sources": {member: field for field, member in SOURCE_MEMBERS.items()},
}

# The flow side a debt party sits on.
_FLOW_SIDE = {"creditor": "provider", "debtor": "recipient"}
# The `time` forms that name a closed range of years.
_CLOSED_YEARS = re.compile(r"\d{4}(?: to \d{4})?")
# A `/v2` problem's `action`: retry the same request, fix it, or stop.
_ACTIONS = frozenset({"retry", "fix", "stop"})
# The members of a `/v2` problem `UpstreamError` names itself; the rest are extensions.
_NAMED_MEMBERS = frozenset(
    {"type", "status", "code", "title", "detail", "action", "retry_after", "trace_id"}
)


class UnstatableArgumentError(ValueError):
    """A `search` argument the `/v2` answer route has no member for."""

    def __init__(self, detail: str, *, pointer: str) -> None:
        super().__init__(detail)
        self.pointer = pointer


def to_answer_request(
    parts: Sequence[SearchPart], *, context: SearchContext | None = None
) -> dict[str, Any]:
    """The route's `parts` body for `parts`, member by member (`PART_MEMBERS`), with
    `context` as its `context` member when it states anything (`context_member`).

    Raises:
        UnstatableArgumentError: a field holds a value no v2 member states.
    """
    body: dict[str, Any] = {"parts": [_part(part, index) for index, part in enumerate(parts)]}
    if context is not None and (member := context_member(context)):
        body["context"] = member
    return body


def context_member(context: SearchContext) -> dict[str, Any]:
    """`context` as the route's `context` member: the user's message, its last
    `MAX_USER_MESSAGE_CHARS` characters, since a turn's amendments and answers are
    appended to it, and the `MAX_CARRIED_ENTRIES` newest carried entries, the list being
    oldest first. Empty when `context` states neither."""
    member: dict[str, Any] = {}
    if context.user_message is not None:
        member["user_message"] = context.user_message[-MAX_USER_MESSAGE_CHARS:]
    if context.carried_entries:
        member["carried_entries"] = [
            entry.model_dump(mode="json", exclude_none=True)
            for entry in context.carried_entries[-MAX_CARRIED_ENTRIES:]
        ]
    return member


def _part(part: SearchPart, index: int) -> dict[str, Any]:
    body: dict[str, Any] = {"text": part.variable}
    if part.entities is not None:
        body["entities"] = [
            _entity(entity, f"/parts/{index}/entities/{row}")
            for row, entity in enumerate(part.entities)
        ]
    if part.time is not None:
        body["time"] = part.time
    if part.unit is not None:
        body["unit"] = part.unit
    if part.open_roles is not None:
        # Two words for one flow side ask for it once: the route's roles are unique.
        body["open_roles"] = list(
            dict.fromkeys(
                _open_role(word, f"/parts/{index}/open_roles/{row}")
                for row, word in enumerate(part.open_roles)
            )
        )
    if part.sources is not None:
        body["sources"] = [
            _source(source, f"/parts/{index}/sources/{row}")
            for row, source in enumerate(part.sources)
        ]
    if part.source_code is not None:
        body["code"] = part.source_code
    if part.separate:
        body["separate"] = True
    _check_every_field_stated(part, PART_MEMBERS, pointer=f"/parts/{index}")
    return body


def _open_role(word: str, pointer: str) -> str:
    """The flow side a v1 role word lists member by member: `provider` or `recipient`, the
    only values the route's `open_roles` takes, so a debt party reads as its flow side."""
    role = ROLE_WORDS.get(word.casefold())
    if role is None:
        raise UnstatableArgumentError(
            f"open role {word!r} names no flow side; use a word for the providing or "
            "receiving side",
            pointer=pointer,
        )
    return _FLOW_SIDE.get(role, role)


def _entity(entity: SearchEntity, pointer: str) -> dict[str, Any]:
    row: dict[str, Any] = {"text": entity.text}
    role = None if entity.role is None else ROLE_WORDS.get(entity.role.casefold())
    if role is not None:
        row["role"] = role
    if entity.members:
        row["members"] = True
    if entity.name is not None:
        row["name"] = entity.name
    if entity.dcid is not None:
        row["node"] = entity.dcid
    _check_every_field_stated(entity, ENTITY_MEMBERS, pointer=pointer)
    return row


def unrecognised_role_warnings(parts: Sequence[SearchPart]) -> list[list[dict[str, Any]]]:
    """Per part, the v1 door's `role_text_not_recognised` warning for each entity whose role
    word is outside `ROLE_WORDS`. The entity goes to the route without a role."""
    return [
        [
            {
                "code": ROLE_TEXT_NOT_RECOGNISED,
                "severity": "warn",
                "detail": (
                    f"role {entity.role!r} did not match any recognised role word "
                    "('from'/'to', or a synonym -- donor/creditor/lender/exporter for "
                    "'from', recipient/debtor/borrower/importer for 'to'); entity "
                    "treated as undirected."
                ),
            }
            for entity in part.entities or ()
            if entity.role is not None and entity.role.casefold() not in ROLE_WORDS
        ]
        for part in parts
    ]


def years_asked(parts: Sequence[SearchPart]) -> list[bool]:
    """Per part, whether the request's `time` names a closed range of years (`YYYY` or
    `YYYY to YYYY`, of `TIME_FORMS`), the one ask v1's digest reads served years against."""
    return [
        part.time is not None and _CLOSED_YEARS.fullmatch(part.time.strip()) is not None
        for part in parts
    ]


def _source(source: SearchSource, pointer: str) -> dict[str, Any]:
    row: dict[str, Any] = {"text": source.text}
    if source.ref is not None:
        row["node"] = source.ref
    if source.exclude:
        row["exclude"] = True
    _check_every_field_stated(source, SOURCE_MEMBERS, pointer=pointer)
    return row


def _check_every_field_stated(
    model: BaseModel, members: Mapping[str, str], *, pointer: str
) -> None:
    """Refuse a field the member table does not carry, so a field added to the tool's
    input reaches the route or refuses, and is never dropped."""
    for field in type(model).model_fields:
        if field not in members and getattr(model, field) is not None:
            raise UnstatableArgumentError(
                f"{field} has no member on dfo-apis' /v2 answer route",
                pointer=f"{pointer}/{field}",
            )


async def ask_answer(
    body: Mapping[str, Any],
    *,
    budget_s: float,
    read_timeout_s: float | None = None,
    tool: str = "search",
) -> dict[str, Any] | ToolResult:
    """POST `body` to the answer route for the buffered JSON answer, or the refusal
    `ToolResult` the tool `tool` returns in its place."""
    try:
        response = await get_client().request(
            "POST",
            ANSWER_ROUTE,
            route=ANSWER_ROUTE,
            json=body,
            headers={"Accept": "application/json"},
            timeout=read_timeout_s,
            deadline=CallDeadline.after(budget_s),
        )
    except UpstreamError as exc:
        return to_tool_result(refusal_for_error(exc, route=("POST", ANSWER_ROUTE), tool=tool))
    try:
        answer = response.json()
    except ValueError as exc:
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(detail=unparsed_detail("search answer", exc))
        )
    if not isinstance(answer, dict) or not isinstance(answer.get("parts"), list):
        return to_tool_result(
            ToolRefusal.upstream_response_unusable(
                detail="the search answer is not an object with a list of parts"
            )
        )
    return answer


def refusal_for_error(
    exc: UpstreamError,
    *,
    route: tuple[str, str],
    tool: str = "search",
    pointer_of: Callable[[str], str] | None = None,
) -> ToolRefusal:
    """`tool`'s refusal of a failed `/v2` call to `route`, its method and path: a 404
    that says dfo-apis does not mount the route's group (`absent_route_group`) as
    `capability_unavailable` naming the setting, logged as an error, since no retry
    mends a deployment that is the wrong one; a `/v2` problem refused as a v1 problem
    of the same code, its `pointer` rebased onto the tool's arguments by `pointer_of`
    (`argument_pointer_of` when `None`); and any other failure as `from_upstream_error`
    refuses it."""
    problem = None if isinstance(exc, UpstreamTransportError) else _problem_of(exc)
    code = problem["code"] if problem is not None else exc.code
    method, path = route
    if (setting := absent_route_group(method, path, status=exc.status, code=code)) is not None:
        detail = route_group_absent_detail(method, path, setting)
        logger.error("%s", detail)
        return ToolRefusal.capability_unavailable(
            detail=detail, trace_id=exc.trace_id, capability_version=exc.capability_version
        )
    if problem is None:
        return from_upstream_error(exc, tool=tool)
    extensions = {k: v for k, v in problem.items() if k not in _NAMED_MEMBERS}
    if isinstance(pointer := extensions.get("pointer"), str):
        extensions["pointer"] = (pointer_of or argument_pointer_of)(pointer)
    if isinstance(cause := extensions.get("cause"), str):
        # A `/v2` problem's `cause` is the sub-code a v1 refusal states as `cause.code`.
        extensions["cause"] = {"code": cause}
    retry_after = problem.get("retry_after")
    detail, trace_id = problem.get("detail"), problem.get("trace_id")
    relayed = UpstreamError(
        status=exc.status,
        code=problem["code"],
        title=problem.get("title") if isinstance(problem.get("title"), str) else None,
        detail=detail if isinstance(detail, str) else None,
        retryable=problem["action"] == "retry",
        trace_id=trace_id if isinstance(trace_id, str) else exc.trace_id,
        capability_version=exc.capability_version,
        body=exc.body,
        extensions=extensions,
        retry_after_s=float(retry_after)
        if isinstance(retry_after, int | float) and not isinstance(retry_after, bool)
        else exc.retry_after_s,
    )
    return from_upstream_error(relayed, tool=tool)


def _problem_of(exc: UpstreamError) -> dict[str, Any] | None:
    """The `/v2` problem `exc` answered: a JSON object with a string `code` and an
    `action`. `UpstreamClient` parses only problems that carry `retryable`, which a `/v2`
    problem has no member for, so it leaves this one's `code` unset."""
    try:
        problem = json.loads(exc.body)
    except ValueError:
        return None
    if not isinstance(problem, dict) or not isinstance(problem.get("code"), str):
        return None
    return problem if problem.get("action") in _ACTIONS else None


def argument_pointer_of(pointer: str) -> str:
    """A pointer into the route's body as a pointer into `search`'s arguments:
    `/parts/0/code` is `/parts/0/source_code`, `/parts/0/entities/1/node` is
    `/parts/0/entities/1/dcid`. A pointer outside the parts is kept as it is."""
    steps = pointer.split("/")
    if len(steps) < 4 or steps[1] != "parts":
        return pointer
    member = steps[3]
    steps[3] = _ARGUMENT_OF_PART_MEMBER.get(member, member)
    rows = _ARGUMENT_OF_ROW_MEMBER.get(member)
    if rows is not None and len(steps) >= 6:
        steps[5] = rows.get(steps[5], steps[5])
    return "/".join(steps)


async def skill_descriptions(answer: Mapping[str, Any]) -> dict[str, str]:
    """Each guide the answer names mapped to its description, from the Skills API list
    route. Empty when the answer names none or the list cannot be read, which leaves the
    digest's skill lines without descriptions."""
    if not answer.get("guides"):
        return {}
    try:
        catalogue = await fetch_skill_list()
    except SkillReadRefused as refused:
        logger.warning(
            "search: the Skills API list read failed, so the skills show no descriptions: %s",
            refused.refusal.message,
        )
        return {}
    return {
        skill.id: skill.description
        for skill in catalogue.value.skills
        if skill.description is not None
    }


def answer_result(
    answer: Mapping[str, Any],
    *,
    descriptions: Mapping[str, str],
    parts: Sequence[SearchPart] = (),
) -> ToolResult:
    """The tool's result for `answer`: the digest in `content`, the small answer in
    `structuredContent` (`structured_answer`), and the answer in `_meta`, beside the
    description of each guide it names that has one. `parts` is the request: a part's
    unrecognised role words add their warning to the answer's part
    (`unrecognised_role_warnings`), and the parts that gave no `time` are marked in
    `_meta` for the digest (`years_asked`)."""
    answer = _with_role_warnings(answer, unrecognised_role_warnings(parts))
    asked = years_asked(parts)
    content = render(collect_v2(answer, skill_descriptions=descriptions, years_asked=asked))
    meta: dict[str, Any] = {SEARCH_ANSWER_META_KEY: dict(answer)}
    if parts:
        meta[SEARCH_YEARS_ASKED_META_KEY] = asked
    guides = {str(guide) for guide in answer.get("guides") or []}
    if named := {key: text for key, text in descriptions.items() if key in guides}:
        meta[SEARCH_SKILL_DESCRIPTIONS_META_KEY] = named
    return ToolResult(
        content=content,
        structured_content=structured_answer(answer),
        meta=meta,
        is_error=False,
    )


def _with_role_warnings(
    answer: Mapping[str, Any], warnings: Sequence[Sequence[dict[str, Any]]]
) -> Mapping[str, Any]:
    """`answer` with each request part's warnings added to the answer part at the same
    position; `answer` itself when there are none or the answer has fewer parts."""
    answered = list(answer.get("parts") or [])
    if not any(warnings) or len(answered) < len(warnings):
        return answer
    for index, extra in enumerate(warnings):
        if extra:
            answered[index] = {
                **answered[index],
                "warnings": [*(answered[index].get("warnings") or []), *extra],
            }
    return {**answer, "parts": answered}


def structured_answer(answer: Mapping[str, Any]) -> dict[str, Any]:
    """The small model-facing answer: the answer's `status`, per part its `label` (its
    `question`), `status`, the datasets a model can pass to `get_data` under the digest's
    caps, each with its sentence as `label`, its departures' `code` and `text`, and its
    warnings' `code` and `message`; then the guide ids as `skills`, and the answer's own
    warnings."""
    structured: dict[str, Any] = {
        "status": answer.get("status"),
        "parts": [_structured_part(part) for part in answer.get("parts") or []],
    }
    if guides := answer.get("guides"):
        structured["skills"] = [str(guide) for guide in guides]
    if warnings := answer.get("warnings"):
        structured["warnings"] = [_structured_warning(w) for w in warnings]
    return structured


def _structured_part(part: Mapping[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "label": part.get("question"),
        "status": part.get("status"),
        "specs": [
            {"spec_id": (offered.get("dataset") or {}).get("id"), "label": offered.get("sentence")}
            for offered in _offered(part)
        ],
    }
    refused = part_refused(part)
    if (departures := part.get("departures")) and not refused:
        entry["departures"] = [
            {"code": d.get("code"), "text": d.get("detail")} for d in departures if d.get("code")
        ]
    if warnings := for_model(part.get("warnings") or [], refused=refused):
        entry["warnings"] = [_structured_warning(w) for w in warnings]
    return entry


def _offered(part: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """What the digest offers for `part`, in its order and under its caps: a definite
    part itself, the candidates, or a no-data part's nearest alternatives."""
    status = part.get("status")
    if status == "definite":
        return [part] if part.get("dataset") else []
    if status == "candidates":
        return list(part.get("candidates") or [])[:CANDIDATE_CAP]
    if status == "no_data":
        nearest = [a for a in part.get("alternatives") or [] if a.get("relation") == "nearest"]
        return nearest[:NEAREST_REAL_CAP]
    return []


def _structured_warning(warning: Mapping[str, Any]) -> dict[str, Any]:
    return {"code": warning.get("code"), "message": warning.get("detail")}
