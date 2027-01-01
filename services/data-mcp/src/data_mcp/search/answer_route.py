"""`search` through dfo-apis' `/v2` answer route (`POST /v2/search/resolve`). dfo-apis writes a
definition row for every dataset id the answer names, so nothing is registered here.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from common.mcp.meta_keys import (
    SEARCH_ANSWER_META_KEY,
    SEARCH_SKILL_DESCRIPTIONS_META_KEY,
    SEARCH_YEARS_ASKED_META_KEY,
)
from common.mcp.refusal import unparsed_detail
from common.mcp.warning_audience import for_model, split_withheld
from common.service.call_limit import CallDeadline
from fastmcp.tools import ToolResult

from data_mcp.refusals.refusal import ToolRefusal, to_tool_result
from data_mcp.refusals.v2_problem import refusal_for_v2_error
from data_mcp.search.digest import ASK_WHICH, CANDIDATE_CAP, NEAREST_REAL_CAP, render
from data_mcp.search.digest_v2 import collect_v2, offered_by, open_name, part_refused
from data_mcp.search.scope import MAX_CARRIED_ENTRIES, MAX_USER_MESSAGE_CHARS
from data_mcp.skills.client import SkillReadRefused, fetch_skill_list
from data_mcp.upstream.errors import UpstreamError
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
"""Every `SearchPart` field and the v2 part member for it."""

ENTITY_MEMBERS: Mapping[str, str] = {
    "text": "text",
    "role": "role",
    "members": "members",
    "name": "name",
    "dcid": "node",
}
"""Every `SearchEntity` field and the v2 entity row member for it."""

SOURCE_MEMBERS: Mapping[str, str] = {"text": "text", "ref": "node", "exclude": "exclude"}
"""Every `SearchSource` field and the v2 source row member for it."""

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
"""The role words of dfo-apis' parsed door (`ROLE_TEXT_AXES` there), casefolded, and the v2 role
each states: a debt party as itself, any other word as its flow side.
"""

_ARGUMENT_OF_PART_MEMBER = {member: field for field, member in PART_MEMBERS.items()}
_ARGUMENT_OF_ROW_MEMBER = {
    "entities": {member: field for field, member in ENTITY_MEMBERS.items()},
    "sources": {member: field for field, member in SOURCE_MEMBERS.items()},
}

_FLOW_SIDE = {
    "provider": "provider",
    "creditor": "provider",
    "recipient": "recipient",
    "debtor": "recipient",
}
_CLOSED_YEARS = re.compile(r"\d{4}(?: to \d{4})?")


class UnstatableArgumentError(ValueError):
    def __init__(self, detail: str, *, pointer: str) -> None:
        super().__init__(detail)
        self.pointer = pointer


def to_answer_request(
    parts: Sequence[SearchPart], *, context: SearchContext | None = None
) -> dict[str, Any]:
    """Raises `UnstatableArgumentError` when a field has a value no v2 member states."""
    body: dict[str, Any] = {"parts": [_part(part, index) for index, part in enumerate(parts)]}
    if context is not None and (member := context_member(context)):
        body["context"] = member
    return body


def context_member(context: SearchContext) -> dict[str, Any]:
    """The user's message is cut to its last characters, since a turn's amendments and answers are
    appended to it, and the carried entries to the newest, the list being oldest first.
    """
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
        # The route refuses two words for one flow side, so the first word asks for it.
        opened: dict[str, str] = {}
        for row, word in enumerate(part.open_roles):
            role = _open_role(word, f"/parts/{index}/open_roles/{row}")
            opened.setdefault(_FLOW_SIDE[role], role)
        body["open_roles"] = list(opened.values())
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
    """dfo-apis elects the table by this word, so a debt party goes as itself."""
    role = ROLE_WORDS.get(word.casefold())
    if role is None:
        raise UnstatableArgumentError(
            f"open role {word!r} names no flow side; use a word for the providing or "
            "receiving side",
            pointer=pointer,
        )
    return role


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
    """The entity goes to the route without a role, so the digest has to say its role word was not
    read.
    """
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
    """Per part, whether `time` names a closed range of years. The digest leaves the served years
    out only beside such a range, when they equal it.
    """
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
    """A field added to the tool's input reaches the route or refuses, and is never dropped."""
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
    """`route` is the method and path. `pointer_of` is `argument_pointer_of` when `None`."""
    return refusal_for_v2_error(
        exc, tool=tool, route=route, pointer_of=pointer_of or argument_pointer_of
    )


def argument_pointer_of(pointer: str) -> str:
    """A pointer outside the parts is kept as it is."""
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
    """For `_meta` alone, where Studio's answer digest reads them. Empty when the answer names no
    guide or the list cannot be read.
    """
    if not answer.get("guides"):
        return {}
    try:
        catalogue = await fetch_skill_list()
    except SkillReadRefused as refused:
        logger.warning(
            "search: the Skills API list read failed, so _meta carries no guide descriptions: %s",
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
    """`parts` is the request, for the warnings on its role words and the years it asked for."""
    answer = _with_role_warnings(answer, unrecognised_role_warnings(parts))
    asked = years_asked(parts)
    content = render(collect_v2(answer, years_asked=asked))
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
    """By position. `answer` itself when it has fewer parts."""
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
    """The small model-facing answer: statuses, the datasets a model can pass to `get_data` under
    the digest's caps, departures, warnings and guide ids.
    """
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
    own, withheld = split_withheld(part.get("warnings") or [], offered_by(part))
    specs: list[dict[str, Any]] = [
        {"spec_id": (offered.get("dataset") or {}).get("id"), "label": offered.get("sentence")}
        for offered in _offered(part)
    ]
    # `specs` is cut to the digest's caps, and a definite part's warning stays on the part.
    for spec, warning in zip(specs, withheld, strict=False):
        if warning:
            spec["warnings"] = [_structured_warning(warning)]
    entry: dict[str, Any] = {
        "label": part.get("question"),
        "status": part.get("status"),
        "specs": specs,
    }
    if said := open_name(part):
        entry["choice"] = f"{said} {ASK_WHICH}"
    refused = part_refused(part)
    if (departures := part.get("departures")) and not refused:
        entry["departures"] = [
            {"code": d.get("code"), "text": d.get("detail")} for d in departures if d.get("code")
        ]
    if warnings := for_model(own, refused=refused):
        entry["warnings"] = [_structured_warning(w) for w in warnings]
    return entry


def _offered(part: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """In the digest's order and under its caps."""
    status = part.get("status")
    if status == "definite":
        return [part] if part.get("dataset") else []
    if status == "candidates":
        return offered_by(part)[:CANDIDATE_CAP]
    return offered_by(part)[:NEAREST_REAL_CAP]


def _structured_warning(warning: Mapping[str, Any]) -> dict[str, Any]:
    return {"code": warning.get("code"), "message": warning.get("detail")}
