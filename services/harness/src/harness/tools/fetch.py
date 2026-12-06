"""The orchestrator's `fetch` helpers: scopes, spec blocks, the fetch record and the roles a search part leaves open."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from data_mcp.get_data.models import GetDataScope
from data_mcp.refusals.codes import ToolErrorCode
from data_mcp.search.tool import SearchPart

from harness.graph.state import (
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPEC_WARNINGS_KEY,
    ORCHESTRATOR_SPECS_KEY,
    stored_mapping,
    stored_sequence,
)
from harness.pipeline.contracts import HarnessCode, chosen_part
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.pins import PartNotResolvedError, resolved_spec
from harness.pipeline.translation.discovery.resolution import resolve_definition
from harness.plan.state.plan_slots import earlier_block, recorded_identity, scope_unread
from harness.plan.terms.parties import open_party, party_role
from harness.tools.call import OrchestratorCall
from harness.turn_records import SearchReading, SiblingReading

# The turn's completed fetches: `_fetch_key` -> the spec_id fetched, its
# summary and the ids of its frames, every one described, or the refusal of a
# fetch that served no observations.
_FETCHES_KEY = "orchestrator:fetches"


# The identity member each `get_data` scope member replaces.
_SCOPE_REPLACES = {"entities": "entities", "window": "requested_window", "facets": "facets"}


class FetchScope(GetDataScope):
    """How a fetch narrows or widens the searched data. Each member given,
    `entities`, `window` or `facets`, replaces that whole member of the
    searched definition; a member left out stays as searched."""


def _spec_block(call: OrchestratorCall, spec_id: str) -> Mapping[str, Any] | None:
    """The spec block this turn's search returned for `spec_id`, else the one
    an earlier turn of the conversation stored (`earlier_block`); `None`
    when neither did."""
    block = stored_mapping(call.state, ORCHESTRATOR_SPECS_KEY).get(spec_id)
    return block if block is not None else earlier_block(spec_id)


async def _recorded_block(surface: ToolSurface | None, spec_id: str) -> Mapping[str, Any] | None:
    """The spec block Search answers now for the definition on record for
    `spec_id` (`planner.plan.recorded_identity`); `None` when none is on record.

    The definition is resolved through data-mcp (`resolve_definition`),
    which stores it for `get_data`, and the block is Search's own part's
    (`resolved_spec`), as `translator.discovery._recorded_source` reads a pin.
    The resolve posts no scope entries, so the block is marked unread where
    it states no scope choices (`planner.plan.scope_unread`).

    Raises:
        DefinitionNotResolvedError: If data-mcp or Search could not be
            reached, Search refused the definition, or there is no surface
            to ask it through.
        PartNotResolvedError: If Search answers it with anything but that
            one dataset.
    """
    recorded = recorded_identity(spec_id)
    if recorded is None:
        return None
    if surface is None:
        raise DefinitionNotResolvedError(
            "this server has no data-mcp surface to resolve it through", retryable=False
        )
    # No block of `spec_id` is on record, which is why it is read: the record
    # holds its identity alone, with no block whose search rows could name it.
    part = await resolve_definition(
        surface,
        spec_id=spec_id,
        identity=recorded.identity,
        named_by=None,
        groups=recorded.groups,
    )
    block = scope_unread(resolved_spec(part, spec_id=spec_id))
    mentions = getattr(recorded, "resolved_sources", ())
    return (
        {**block, "_resolved_sources": [mention.model_dump(mode="json") for mention in mentions]}
        if mentions
        else block
    )


@dataclass(frozen=True)
class _Fetched:
    """What a `fetch` returns before the one rename at its return point:
    `result`; `series`, the spec_id `get_data` was called with where a price
    default served the part through one, every mention of which the result
    names as the part (`_named_as`); and whether the result is added to the
    part's readings (`attach`, `_attach_fetch`), with `served` and `args`."""

    result: dict[str, Any]
    series: str | None = None
    attach: bool = True
    served: Mapping[str, Any] | None = None
    args: Mapping[str, Any] | None = None


def _named_as(value: Any, series: str, part: str) -> Any:
    """`value`, part of a `fetch` result, with every mention of `series`, the
    spec_id `get_data` was called with, naming `part`, the spec_id the model
    fetched: no surface the model reads names a default's series."""
    if series == part:
        return value
    if isinstance(value, str):
        return value.replace(series, part)
    if isinstance(value, Mapping):
        return {key: _named_as(item, series, part) for key, item in value.items()}
    if isinstance(value, list):
        return [_named_as(item, series, part) for item in value]
    return value


def _unresolved_refusal(
    spec_id: str, exc: DefinitionNotResolvedError | PartNotResolvedError
) -> dict[str, Any]:
    """The refusal of a `fetch` whose definition on record `_recorded_block`
    could not read a block for."""
    if isinstance(exc, DefinitionNotResolvedError) and exc.retryable:
        return {
            "spec_id": spec_id,
            "refusal": f"Search could not be reached to read {spec_id} just now ({exc}). Fetch "
            "it again, or answer without this data.",
            "code": HarnessCode.TRANSIENT_UNAVAILABLE.value,
        }
    reason = str(exc) if isinstance(exc, DefinitionNotResolvedError) else exc.fault.value
    return {
        "spec_id": spec_id,
        "refusal": f"Search no longer reads {spec_id} as one dataset ({reason}), so it cannot "
        "be fetched. Fetch a spec_id this turn's search returned, or search again.",
        "code": ToolErrorCode.DEFINITION_NOT_HELD.value,
    }


async def _within[T](call: Awaitable[T], seconds: float | None) -> T:
    """`call` awaited within `seconds`, unbounded for `None`. Raises
    `TimeoutError` past them, and at once with none left, `call` not run."""
    if seconds is None:
        return await call
    if seconds <= 0:
        if isinstance(call, Coroutine):
            call.close()
        raise TimeoutError
    async with asyncio.timeout(seconds):
        return await call


def _empty_outcome(data: dict[str, Any]) -> dict[str, Any]:
    """`data`, a `get_data` outcome that served no observations, as the refusal `fetch`
    gives for it, with apis' own `empty_result` warning when it sent one."""
    warning = next(
        (w for w in data.get("warnings") or [] if w.get("code") == HarnessCode.EMPTY_RESULT), {}
    )
    said = f" ({warning['message']})" if warning.get("message") else ""
    message = (
        f"This data holds no observations for the places and period asked{said}. Fetching it "
        "again unchanged returns nothing: change the places or period, or answer without it."
    )
    return {
        "outcome": "refusal",
        "refusal": {"code": HarnessCode.EMPTY_RESULT.value, "message": message},
    }


def _attach_fetch(
    call: OrchestratorCall,
    result: dict[str, Any],
    *,
    served: Mapping[str, Any] | None = None,
    args: Mapping[str, Any] | None = None,
) -> None:
    """Add a `fetch` result to every stored search reading of its spec_id,
    with `served`, how `get_data` says the frame was counted
    (`harness.scope_choices.served_facts`), when it said, and `args`, the
    call's arguments that shape its frame (`FetchReading.args`).

    A spec_id that no reading of this turn holds as its own, but one offered
    as a candidate, as another count (`SearchReading.alternatives`) or as
    the same count in other prices (`SearchReading.other_prices`), first
    gains a reading of its own, read from its block (`chosen_part`) with the
    offering reading's text, skills and departures and asked parties and
    its own warnings, else the offering reading's. The offering reading is
    the newest reading offering the spec_id in any of those ways, this
    turn's before the earlier turns' (`ORCHESTRATOR_PRIOR_LEDGER_KEY`), so a
    fetch of what an earlier answer offered, a count chip's included
    (`harness.graph.switch`), reads as that offer, and this turn's offer
    wins over an older one (`_offering`). A spec_id offered as another
    count or in other prices is a sibling, and its reading names the
    reading it is a sibling of (`SearchReading.sibling_of`) and the count
    it reads. Another count names the count Search elected for the part
    (`_elected_count`), and a fetch
    of a count Search elected, or of one any reading holds as its own
    count, is no sibling: its reading states its block's own count.
    """
    spec_id = result["spec_id"]
    state = call.state
    searches = [
        SearchReading.model_validate(stored)
        for stored in stored_sequence(state, ORCHESTRATOR_SEARCHES_KEY)
    ]
    earlier = [
        SearchReading.model_validate(stored)
        for stored in stored_mapping(state, ORCHESTRATOR_PRIOR_LEDGER_KEY).get("readings") or ()
    ]
    newest_first = [*reversed(searches), *reversed(earlier)]
    block = stored_mapping(state, ORCHESTRATOR_SPECS_KEY).get(spec_id)
    found = _offering(newest_first, spec_id)
    if block and found is not None and all(r.spec_id != spec_id for r in searches):
        offered, link = found
        if link is not None and link.axis == "what":
            root = _elected_count(newest_first, offered)
            elected = root == spec_id or any(
                r.spec_id == spec_id and r.other_count_of is None for r in newest_first
            )
            link = None if elected else link.model_copy(update={"spec_id": root})
        warnings = (state.get(ORCHESTRATOR_SPEC_WARNINGS_KEY) or {}).get(spec_id)
        if warnings is None:
            warnings = [w.model_dump() for w in offered.warnings]
        chosen = SearchReading.from_part(
            {**chosen_part(block, variable=offered.text), "warnings": warnings},
            skills=offered.skills,
            observed_at=datetime.now(UTC),
        )
        update: dict[str, Any] = {
            "separate": offered.separate,
            "departures": offered.departures,
            "asked_roles": offered.asked_roles,
            "open_roles": offered.open_roles,
            "share_over": offered.share_over,
        }
        if link is not None:
            counted_as = link.label if link.axis == "what" else offered.counted_as
            update |= {"sibling_of": link, "counted_as": counted_as}
        searches.append(chosen.model_copy(update=update))
    state[ORCHESTRATOR_SEARCHES_KEY] = [
        (
            reading.with_fetch(result, served=served, args=args)
            if reading.spec_id == spec_id
            else reading
        ).model_dump(mode="json")
        for reading in searches
    ]


def _open_roles(part: SearchPart) -> list[str]:
    """The flow parties `part` asks to hold open, each as `planner.parties.open_party` reads its word.

    A word for one kind of flow gives its `PARTY_ROLES` word, and a word
    naming a side alone its role column: "lenders" gives "creditor" and
    "from" gives "origin".
    """
    return list(dict.fromkeys(role for word in part.open_roles or () if (role := open_party(word))))


def _share_sides(part: SearchPart) -> list[str]:
    """The role column of each side of the flow a `share_of` operation of `part` runs over.

    A share over `origin` divides by a whole spanning every giving party:
    "the United States' share of ODA to Kenya" is one.
    """
    return list(
        dict.fromkeys(
            operation.over
            for operation in part.operations or ()
            if operation.verb == "share_of" and operation.over in ("origin", "destination")
        )
    )


def _offering(
    readings: Sequence[SearchReading], spec_id: str
) -> tuple[SearchReading, SiblingReading | None] | None:
    """The first of `readings` offering `spec_id`, with the link a reading of
    `spec_id` keeps to it: `None` for a candidate, a `SiblingReading` for
    another count (axis `what`) or the same count in other prices (axis
    `unit`). Each reading's candidates, other counts and other prices are
    read together, so the newest reading offering `spec_id` wins.
    `None` when no reading offers `spec_id`."""
    for reading in readings:
        if any(candidate.spec_id == spec_id for candidate in reading.candidates):
            return reading, None
        if reading.spec_id is None:
            continue
        for axis, offers in (("what", reading.alternatives), ("unit", reading.other_prices)):
            label = next((offer.label for offer in offers if offer.spec_id == spec_id), None)
            if label is not None:
                return reading, SiblingReading(spec_id=reading.spec_id, axis=axis, label=label)
    return None


def _elected_count(readings: Sequence[SearchReading], offering: SearchReading) -> str:
    """The spec_id of the count Search elected for the part `offering` reads.

    `offering`'s own, unless it is another count of a part
    (`SearchReading.other_count_of`): then the count that names, followed
    back through `readings`, newest first, to a reading that is no other
    count. A stored reading can name another count in place of the elected
    one, which this follows past. A link that loops or leaves `readings`
    ends at the last spec_id it named.
    """
    assert offering.spec_id is not None
    current, seen = offering, {offering.spec_id}
    while (previous := current.other_count_of) is not None and previous not in seen:
        seen.add(previous)
        found = next((r for r in readings if r.spec_id == previous), None)
        if found is None:
            return previous
        current = found
    # Each reading followed holds the spec_id it was found by.
    assert current.spec_id is not None
    return current.spec_id


def _asked_roles(part: SearchPart) -> list[str]:
    """The flow parties `part` asks for, as `planner.parties.PARTY_ROLES` words.

    Each entity's `role` and each of `open_roles` that names one party
    (`planner.parties.party_role`): "to" and "recipients" give "recipient".
    """
    words = [entity.role for entity in part.entities or () if entity.role]
    words += part.open_roles or []
    return list(dict.fromkeys(role for word in words if (role := party_role(word))))


def _fetch_key(args: Mapping[str, Any], block: Mapping[str, Any] | None) -> str:
    """What a `get_data` call with `args` retrieves, as a canonical JSON key.

    Two calls with one key retrieve the same data. A spec_id stands for its
    definition's identity, so the key holds the identity in its place, less
    what the call's own arguments settle: each scope member replaces its
    identity member. Two spec_ids whose remaining identity members agree
    share a key.
    A spec with no identity on record keys on its spec_id.

    The identity's `open_roles` stay in the key whatever the scope binds, so
    an open-origin spec and a plain one scoped to the same debtor key apart.
    A scope that binds an open axis yields a key of its own, so the fetch
    misses the cache and retrieves the matching data.
    """
    identity = ((block or {}).get("definition") or {}).get("identity")
    if not isinstance(identity, Mapping):
        return json.dumps(args, sort_keys=True)
    standing = dict(identity)
    scope = args.get("scope") or {}
    for member, field in _SCOPE_REPLACES.items():
        if member in scope:
            standing.pop(field, None)
    retrieved = {key: value for key, value in args.items() if key != "spec_id"}
    return json.dumps({**retrieved, "identity": standing}, sort_keys=True)
