"""dfo-apis' route 5 wholes served from a resolve-route double of Search's `whole` request.

The planner asks route 5 for a declared whole (`POST /v2/datasets` with `{base, whole}`)
and describes the dataset it answers on route 4 (`{"base": id}`)
(`harness.plan.search.dataset_edit.whole_answer`). The planner tests hold their wholes as
doubles of Search's resolve-route `whole` request, which answer a whole spec block stating
`resolved.scope_choices.derived`. `Route5Wholes` serves route 5 from such a double: it
asks it for the part's whole as the resolve route took it, then answers the whole's dataset id with
the `whole` route 5 states (`DatasetWhole`, read from `derived`), the describe with a
`/v2` part listing the whole's scope options, and a refusal as route 5's 422 problem with
its cause and each alternative as a ready edit.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator, Awaitable, Mapping
from contextlib import asynccontextmanager
from typing import Any

import httpx2
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import (
    record_lookup_client,
    reset_record_lookup,
    set_record_lookup,
)
from common.mcp.meta_keys import SEARCH_ENVELOPE_META_KEY
from harness.plan.search.alternatives import DatasetWhole
from harness.plan.search.envelope import source_from_spec_block
from harness.plan.search.families import open_entity_axes_of
from harness.plan.search.groups import (
    WHOLE_COLUMNS,
    readable_groups,
    readable_wire_groups,
    wire_groups,
)
from harness.plan.search.scope_choices import option_axis, part_scope
from harness.plan.state.slot import SessionState
from harness.plan.state.standing import held_sources

# What a `/v2` part states as settling a scope choice of each v1 provenance.
SETTLED_BY = {"explicit": "asked", "carried": "carried", "default": "assumed"}

# The `/v2` name kind of a party on each v1 role column.
_ENTITY_KIND = {"origin": "provider", "destination": "recipient"}

# The public role of each v1 role column, as a `/v2` part's `entity_axes` names it.
_PUBLIC_ROLE = {"origin": "provider", "destination": "recipient", "observationAbout": "place"}

# The release the describe of every served whole answers under.
RELEASE = "a" * 64


class Route5Wholes:
    """Route 5 and route 4, served from `surface`, a double of Search's resolve-route
    `whole` request, for the parts `state` holds.

    `posts` holds each route 5 body as posted, and `wholes` each whole block
    `surface` answered, by spec_id."""

    def __init__(self, surface: Any, state: SessionState) -> None:
        self.surface = surface
        self.state = state
        self.posts: list[dict[str, Any]] = []
        self.wholes: dict[str, dict[str, Any]] = {}

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content) if request.content else {}
        if request.url.path == "/v2/datasets" and "whole" in body:
            self.posts.append(body)
            return await self._whole(body["base"], body["whole"])
        if request.url.path == "/v2/datasets" and body.get("base") in self.wholes:
            self.posts.append(body)
            return self._windowed(body["base"], (body.get("set") or {}).get("window") or {})
        if request.url.path == "/v2/search/resolve" and body.get("base") in self.wholes:
            block = self.wholes[body["base"]]
            return httpx2.Response(200, json={"release": RELEASE, "parts": [described(block)]})
        dataset = request.url.path.removeprefix("/v2/datasets/")
        if request.method == "GET" and dataset in self.wholes:
            definition = stored_definition(self.wholes[dataset])
            return httpx2.Response(200, json={"id": dataset, "definition": definition})
        return _problem(404, "dataset_unknown", "fix")

    def _windowed(self, base: str, window: Mapping[str, Any]) -> httpx2.Response:
        """Route 5's answer to the edit setting the window of `base`, a whole it stored, to
        `window`: the whole's block over that range, stored under an id of its own."""
        block = json.loads(json.dumps(self.wholes[base]))
        spec_id = (
            "spec_"
            + hashlib.sha256(json.dumps([base, dict(window)], sort_keys=True).encode()).hexdigest()[
                :32
            ]
        )
        block["spec_id"] = spec_id
        identity = block["definition"]["identity"]
        identity["requested_window"] = {
            "kind": "range",
            "start_year": window["from"],
            **({"end_year": window["to"]} if window.get("to") is not None else {}),
        }
        self.wholes[spec_id] = block
        return httpx2.Response(201, json={"id": spec_id, "kind": "base"})

    async def _whole(self, base: str, whole: Mapping[str, Any]) -> httpx2.Response:
        """Search's whole of `base` on `whole["axis"]`, asked of `surface` as the
        resolve-route `whole` request, as route 5 answers it."""
        axis = whole["axis"]
        source = held_sources(self.state).get(base)
        block = source.spec_block(base) if source is not None else None
        scope = part_scope(base, block)
        definition = (block or {}).get("definition") or {}
        identity = scope.base.identity if scope is not None else definition.get("identity")
        groups = readable_wire_groups(block or {}, leaving_out=WHOLE_COLUMNS.get(axis))
        if block is None or not isinstance(identity, Mapping) or groups is None:
            return _problem(422, "dataset_unknown", "fix")
        arguments: dict[str, Any] = {
            "spec_id": scope.base.spec_id if scope is not None else base,
            "identity": dict(identity),
            "scope_entries": [
                entry.model_dump(mode="json", exclude_none=True)
                for entry in (scope.entries if scope is not None else ())
            ],
            "whole": {"axis": axis},
        }
        if groups:
            arguments["entity_groups"] = wire_groups(groups)
        answer = await self.surface.call_tool(op="resolve_definition", arguments=arguments)
        if answer.is_error:
            return _refused(base, axis, answer.structured_content or {})
        parts = ((answer.meta or {}).get(SEARCH_ENVELOPE_META_KEY) or {}).get("parts") or []
        if len(parts) != 1:
            # Search answering no one part says nothing of whether the part has a whole.
            return _problem(502, "upstream_error", "fix")
        (part,) = parts
        spec = part.get("spec") if part.get("status") == "definite" else None
        scope_choices = ((spec or {}).get("resolved") or {}).get("scope_choices") or {}
        derived = scope_choices.get("derived")
        if not isinstance(spec, Mapping):
            return _problem(502, "upstream_error", "fix")
        if not isinstance(derived, Mapping):
            # An answer stating no derived whole, as route 5 answering with no `whole`.
            return httpx2.Response(201, json={"id": spec["spec_id"], "kind": "base"})
        self.wholes[spec["spec_id"]] = _with_provider(spec, block, derived)
        return httpx2.Response(
            201, json={"id": spec["spec_id"], "kind": "base", "whole": minted(spec, derived)}
        )


def _refused(base: str, axis: str, refusal: Mapping[str, Any]) -> httpx2.Response:
    """Search's refusal of the whole request, as data-mcp relays it, as route 5's
    problem: retryable where data-mcp marks it so, else a fix carrying Search's code,
    cause and words, with each option it offers as a ready whole edit."""
    if refusal.get("retry_mode") == "retry_after_delay":
        return _problem(503, "upstream_unavailable", "retry", detail=refusal.get("message"))
    fix = refusal.get("fix") if isinstance(refusal.get("fix"), Mapping) else {}
    offered = [
        item
        for item in fix.get("alternatives") or ()
        if isinstance(item, Mapping)
        and isinstance(item.get("ref"), str)
        and isinstance(item.get("label"), str)
    ]
    return _problem(
        422,
        refusal.get("upstream_code") or refusal.get("code") or "upstream_error",
        "fix",
        detail=fix.get("detail"),
        cause=fix.get("cause") if isinstance(fix.get("cause"), str) else None,
        alternatives=[
            {
                "relation": "edit",
                "label": item["label"],
                "edit": {"base": base, "whole": {"axis": axis, "option": item["ref"]}},
            }
            for item in offered
        ],
    )


def _problem(
    status: int,
    code: str,
    action: str,
    *,
    detail: str | None = None,
    cause: str | None = None,
    alternatives: list[dict[str, Any]] | None = None,
) -> httpx2.Response:
    """Route 5's `/v2` problem of `status`."""
    body: dict[str, Any] = {"code": code, "action": action, "status": status}
    if detail:
        body["detail"] = detail
    if cause:
        body["cause"] = cause
    if alternatives:
        body["alternatives"] = alternatives
    return httpx2.Response(status, json=body)


def _with_provider(
    whole: Mapping[str, Any], part: Mapping[str, Any], derived: Mapping[str, Any]
) -> dict[str, Any]:
    """`whole`, a whole's spec block, stating the provider choice `derived` says it
    counts on, as route 4 lists every option of each rule axis on a part: where its
    scope record holds no provider choice, the part's, active on that option."""
    copied = json.loads(json.dumps(whole))
    provider = (derived.get("whole") or {}).get("provider")
    scope = (copied.get("resolved") or {}).get("scope_choices")
    choices = (scope or {}).get("choices") or []
    if not isinstance(provider, str) or any(c["axis"] == "provider" for c in choices):
        return copied
    stated = ((part.get("resolved") or {}).get("scope_choices") or {}).get("choices") or ()
    held = next((c for c in stated if c["axis"] == "provider"), None)
    if held is None or scope is None:
        return copied
    scope["choices"] = [*choices, {**held, "active": provider, "provenance": "default"}]
    return copied


def minted(block: Mapping[str, Any], derived: Mapping[str, Any]) -> dict[str, Any]:
    """Route 5's `whole` member for the whole spec block `block`, whose
    `resolved.scope_choices.derived` is `derived`: its axis and kind, the option the
    whole takes, labelled by the whole's provider choice or the set it binds on that
    side, and the side option a provider whole moved beside it."""
    axis = derived["axis"]
    option_id = derived["whole"]["option_id"]
    if axis == "provider":
        label = _option_label(block, option_id) or option_id
    else:
        label = _set_label(block, WHOLE_COLUMNS[axis]) or f"every {axis}"
    whole: dict[str, Any] = {
        "axis": axis,
        "kind": derived["kind"],
        "option": {"id": option_id, "label": label},
    }
    rebind = derived.get("rebind")
    if isinstance(rebind, str):
        side = option_axis(rebind)
        column = WHOLE_COLUMNS.get(side)
        whole["rebind"] = {
            "id": rebind,
            "label": (_set_label(block, column) if column else None) or f"every {side}",
        }
    return whole


def route5_whole(block: Mapping[str, Any]) -> DatasetWhole:
    """Route 5's statement of the whole spec block `block`, which states
    `resolved.scope_choices.derived` as Search derived it (`minted`)."""
    return DatasetWhole.of(minted(block, block["resolved"]["scope_choices"]["derived"]))


def described(block: Mapping[str, Any]) -> dict[str, Any]:
    """The `/v2` part route 4 describes the dataset of `block`, a spec block, with: its
    dataset, sentence and the options of each scope choice it states."""
    choices = ((block.get("resolved") or {}).get("scope_choices") or {}).get("choices") or ()
    alternatives = [
        {
            "relation": "scope",
            "axis": choice["axis"],
            "id": option["option_id"],
            "label": option["label"],
            "active": option["option_id"] == choice["active"],
            "available": (option.get("availability") or {}).get("status") != "unavailable",
            **(
                {"settled_by": SETTLED_BY.get(choice.get("provenance"), "assumed")}
                if option["option_id"] == choice["active"]
                else {}
            ),
        }
        for choice in choices
        for option in choice.get("options") or ()
    ]
    resolved = block.get("resolved") or {}
    coverage = resolved.get("coverage") or {}
    window = coverage.get("window") or {}
    facets = resolved.get("facets") or {}
    names = [
        {
            "kind": _ENTITY_KIND.get(entity["role"], "place"),
            "about": f"{entity['role']}:{entity['ref']}",
            "node": entity["ref"],
            "label": entity.get("label") or entity["ref"],
            "role": "served",
        }
        for entity in resolved.get("entities") or ()
    ] + [
        {"kind": kind, "node": facet["ref"], "label": facet.get("label"), "role": "served"}
        for key, kind in (("unit", "unit"), ("provenance", "source"))
        if isinstance(facet := facets.get(key), Mapping) and facet.get("ref")
    ]
    stat_vars = resolved.get("stat_vars") or {}
    members = {
        key: value
        for key, value in (
            ("count", stat_vars.get("member_count")),
            ("served", stat_vars.get("served_count")),
        )
        if isinstance(value, int)
    }
    try:
        read = source_from_spec_block(block)
    except ValueError:
        read = None
    return {
        "status": "definite",
        "dataset": {"id": block["spec_id"], "href": f"/v2/datasets/{block['spec_id']}"},
        "sentence": resolved.get("rendered_sentence") or "",
        "coverage": {
            "kind": coverage.get("kind") or "exact",
            "from": window.get("start_year"),
            "to": window.get("end_year"),
            "rows": coverage.get("observation_count", 1 if coverage.get("has_data") else 0),
        },
        **({"members": members} if members else {}),
        "open_axes": [
            {"axis": axis.property, "summable": axis.summable}
            for axis in (read.open_axes if read is not None else ())
        ],
        "entity_axes": [
            {"role": _PUBLIC_ROLE[axis.column], "members": axis.member_count}
            for axis in (read.open_entity_axes if read is not None else None) or ()
            if axis.column in _PUBLIC_ROLE and axis.member_count is not None
        ],
        "names": names,
        "alternatives": alternatives,
    }


def stored_definition(block: Mapping[str, Any]) -> dict[str, Any]:
    """The definition route 6 stores for the dataset of `block`, a spec block, as
    identity version 2: its shape, the parties its identity binds on each role, the
    roles it leaves open, and its window."""
    identity = (block.get("definition") or {}).get("identity") or {}
    shape = identity.get("shape") or {}
    window = identity.get("requested_window") or {}
    open_roles = sorted(
        {*(identity.get("open_roles") or ())}
        | {axis.column for axis in open_entity_axes_of(block.get("resolved") or {})}
    )
    definition: dict[str, Any] = {
        "identity_version": 2,
        "shape": {
            key: value
            for key, value in (
                ("population_type", shape.get("population_type")),
                ("measure", shape.get("measured_property")),
                ("stat_type", shape.get("stat_type")),
                ("measurement_qualifier", shape.get("measurement_qualifier")),
            )
            if isinstance(value, str)
        },
        "roles": {role: list(refs) for role, refs in (identity.get("entities") or {}).items()},
        "window": (
            {"kind": "range", "from": window["start_year"], "to": window["end_year"]}
            if window.get("kind") == "range"
            else {"kind": window.get("kind") or "all"}
        ),
    }
    if open_roles:
        definition["open_roles"] = open_roles
    return definition


def _option_label(block: Mapping[str, Any], option_id: str) -> str | None:
    choices = ((block.get("resolved") or {}).get("scope_choices") or {}).get("choices") or ()
    return next(
        (
            option["label"]
            for choice in choices
            for option in choice.get("options") or ()
            if option["option_id"] == option_id
        ),
        None,
    )


def _set_label(block: Mapping[str, Any], column: str) -> str | None:
    return next(
        (group.label for group in readable_groups(block) or () if group.role == column), None
    )


@asynccontextmanager
async def route5_wholes(surface: Any, state: SessionState) -> AsyncIterator[Route5Wholes]:
    """Install a process dfo-apis client serving route 5 wholes from `surface`
    (`Route5Wholes`) for the parts `state` holds, removed on exit. A client a test
    installed itself stands, and serves nothing from `surface`."""
    served = Route5Wholes(surface, state)
    if record_lookup_client() is not None:
        yield served
        return
    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=httpx2.MockTransport(served.handle),
            max_attempts=1,
        )
    )
    try:
        yield served
    finally:
        await reset_record_lookup()


async def through_route5(surface: Any, state: SessionState, answer: Awaitable[Any]) -> Any:
    """`answer`, a planner call reading sources through `surface`, awaited with route 5
    wholes served from `surface` (`route5_wholes`)."""
    async with route5_wholes(surface, state):
        return await answer
