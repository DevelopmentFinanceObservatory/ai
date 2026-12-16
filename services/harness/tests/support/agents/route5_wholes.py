"""dfo-apis' route 5 wholes served from a double of Search's `whole` request.

The planner asks route 5 for a declared whole (`POST /v2/datasets` with `{base, whole}`)
and describes the dataset it answers on route 4 (`{"base": id}`)
(`harness.plan.search.dataset_edit.whole_answer`). The planner tests hold their wholes as
doubles of Search's `whole` request, which answer a whole spec block stating
`resolved.scope_choices.derived`. `Route5Wholes` serves route 5 from such a double: it
asks it for the whole of the stored dataset `base` (`{spec_id, definition, options,
whole}`: the definition route 6 stores for it and the scope options route 4 describes it
on as active), then answers the whole's dataset id with the `whole` route 5 states
(`DatasetWhole`, read from `derived`), the describe with a `/v2` part listing the whole's
scope options, and a refusal as route 5's 422 problem with its cause and each alternative
as a ready edit.

It answers the edit counting a dataset on scope options (`{base, options}`, the ready
edit `described` lists on each option) with the dataset `surface` compiles on those
options as data-mcp's `resolve_definition`, and describes it.

It also answers the edit setting the window of a dataset the session holds, or of one
whose definition a search in the conversation recorded
(`harness.agents.planner.reads.source_reads.mint_window`): the dataset's definition over
that window, stored under the id of a version 2 dataset it already knows with that
definition, else under `minted_id`'s, as dfo-apis stores one dataset per definition. The
definition is the base's own as route 6 serves it, so two bases over one window are two
datasets.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import AsyncIterator, Awaitable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any

import httpx2
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import (
    record_lookup_client,
    reset_record_lookup,
    set_record_lookup,
)
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from dfo_analysis_engine.vocabulary.place_type import FLOW_ROLE_COLUMNS
from harness.db import version_1
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.pipeline.translation.discovery.log import load_log
from harness.plan.search.alternatives import DatasetWhole
from harness.plan.search.answer import spec_block_view
from harness.plan.search.envelope import ANSWER_ENTRY_KEY, source_from_spec_block
from harness.plan.search.families import count
from harness.plan.search.groups import (
    WHOLE_COLUMNS,
    readable_groups,
)
from harness.plan.search.scope_choices import PLANNER_AXES_BLOCK_KEY, option_axis
from harness.plan.state.plan_slots import (
    PinSource,
    dataset_window,
    recorded_identity,
    requested_window,
)
from harness.plan.state.slot import SessionState
from harness.plan.state.standing import held_sources
from harness.plan.terms.workflow import OpenEntityAxis, SelectedSource
from testkit.harness.data_mcp_definitions import SearchStub, StubDataset, problem

# What a `/v2` part states as settling a scope choice of each v1 provenance.
SETTLED_BY = {"explicit": "asked", "carried": "carried", "default": "assumed"}

# The `/v2` name kind of a party on each v1 role column.
_ENTITY_KIND = {"origin": "provider", "destination": "recipient"}

# The public role of each v1 role column, as a `/v2` part's `entity_axes` names it.
_PUBLIC_ROLE = {"origin": "provider", "destination": "recipient", "observationAbout": "place"}

# The release the describe of every served whole answers under.
RELEASE = "a" * 64

# Where a double of Search's `whole` request puts the whole it compiled: `{"parts": [{"status",
# "spec"}]}`, its spec block stating `resolved.scope_choices.derived`. Only `Route5Wholes`
# reads it, and serves the whole as route 5 and route 4 state it.
WHOLE_ANSWER_META_KEY = "org.one.dfo.test/search_whole"


class Route5Wholes:
    """Route 5 and route 4, served from `surface`, a double of Search's
    `whole` request, for the parts `state` holds. Route 6 also answers each dataset
    the surface compiled (`compiled_answer`) from the surface's `definitions`.

    `posts` holds each route 5 body as posted, and `wholes` each whole block
    `surface` answered, by spec_id."""

    def __init__(self, surface: Any, state: SessionState) -> None:
        self.surface = surface
        self.state = state
        self.posts: list[dict[str, Any]] = []
        self.wholes: dict[str, dict[str, Any]] = {}
        self.definitions: dict[str, dict[str, Any]] = {}
        self.edited: dict[str, dict[str, Any]] = {}

    async def handle(self, request: httpx2.Request) -> httpx2.Response:  # noqa: PLR0911 -- one answer per route
        body = json.loads(request.content) if request.content else {}
        if request.url.path == "/v2/datasets" and "whole" in body:
            self.posts.append(body)
            return await self._whole(body["base"], body["whole"])
        window = (
            (body.get("set") or {}).get("window")
            if set(body.get("set") or {}) == {"window"}
            else None
        )
        if request.url.path == "/v2/datasets" and isinstance(window, Mapping):
            self.posts.append(body)
            return self._windowed(str(body.get("base")), window)
        if request.url.path == "/v2/datasets" and set(body) == {"base", "options"}:
            self.posts.append(body)
            return await self._edited(str(body["base"]), body["options"])
        if request.url.path == "/v2/search/resolve" and body.get("base") in self.wholes:
            block = self.wholes[body["base"]]
            return httpx2.Response(200, json={"release": RELEASE, "parts": [described(block)]})
        if request.url.path == "/v2/search/resolve" and body.get("base") in self.edited:
            part = self.edited[body["base"]]
            return httpx2.Response(200, json={"release": RELEASE, "parts": [part]})
        dataset = request.url.path.removeprefix("/v2/datasets/")
        if request.method == "GET" and dataset in self.wholes:
            definition = self.definitions.get(dataset) or stored_definition(self.wholes[dataset])
            return httpx2.Response(200, json={"id": dataset, "definition": definition})
        compiled = getattr(self.surface, "definitions", None)
        if request.method == "GET" and isinstance(compiled, Mapping) and dataset in compiled:
            return httpx2.Response(200, json={"id": dataset, "definition": compiled[dataset]})
        return _problem(404, "dataset_unknown", "fix")

    async def _edited(self, base: str, options: Sequence[str]) -> httpx2.Response:
        """Route 5's answer to the edit counting `base` on the scope `options`: the
        dataset `surface` compiles `base` on as data-mcp's `resolve_definition`
        (`{spec_id, scope_options}`), its refusal as route 5's problem."""
        answer = await self.surface.call_tool(
            op="resolve_definition",
            arguments={"spec_id": base, "scope_options": list(options)},
        )
        if answer.is_error:
            (option,) = options
            return _refused_edit(base, option, answer.structured_content or {})
        parts = ((answer.meta or {}).get(SEARCH_ANSWER_META_KEY) or {}).get("parts") or []
        if len(parts) != 1 or parts[0].get("status") != "definite":
            return _problem(502, "upstream_error", "fix")
        (part,) = parts
        dataset = part["dataset"]["id"]
        self.edited[dataset] = part
        return httpx2.Response(201, json={"id": dataset, "kind": "base"})

    def _windowed(self, base: str, window: Mapping[str, Any]) -> httpx2.Response:
        """Route 5's answer to the edit setting the window of `base` to `window`: the
        definition of `base` over `window`, stored under the id of the dataset that
        definition is. `base` is a whole this double stored, a dataset the session holds
        a block for, or one whose definition a search in the conversation recorded; any
        other base is refused with route 5's 404."""
        block = self._block_of(base)
        stored = self._definition_of(base)
        if block is None or stored is None:
            return _problem(404, "dataset_unknown", "fix")
        definition = {**stored, "window": dict(window)}
        spec_id = next(
            (held for held, stored in self._stored().items() if stored == definition), None
        ) or minted_id(definition)
        copy = json.loads(json.dumps(block))
        copy["spec_id"] = spec_id
        copy.setdefault("definition", {}).setdefault("identity", {})
        copy["definition"]["identity"]["requested_window"] = requested_window(window)
        self.wholes.setdefault(spec_id, copy)
        self.definitions.setdefault(spec_id, definition)
        return httpx2.Response(201, json={"id": spec_id, "kind": "base"})

    def _known(self) -> dict[str, Mapping[str, Any]]:
        """Each dataset's block this double can describe: the session's held blocks,
        then the wholes and copies it stored."""
        known: dict[str, Mapping[str, Any]] = {}
        for spec_id, source in held_sources(self.state).items():
            block = source.spec_block(spec_id)
            if isinstance(block, Mapping):
                known[spec_id] = block
        return {**known, **self.wholes}

    def _stored(self) -> dict[str, dict[str, Any]]:
        """The version 2 definition of each dataset this double knows as one: the copies
        it stored, and each held block whose identity is a version 2 definition. A
        version 1 dataset or a malformed identity names no stored dataset, since route 5
        stores version 2 definitions alone."""
        stored = {
            spec_id: dict(identity)
            for spec_id, block in self._known().items()
            if isinstance(identity := (block.get("definition") or {}).get("identity"), Mapping)
            and identity.get("identity_version") == 2
        }
        return {**stored, **self.definitions}

    def _block_of(self, spec_id: str) -> Mapping[str, Any] | None:
        """The block of `spec_id` (`_known`), else a block stating only the identity a
        search in the conversation, or discovery's log, recorded for it."""
        block = self._known().get(spec_id)
        if block is not None:
            return block
        recorded = recorded_identity(spec_id) or load_log(self.state).recorded_definition(spec_id)
        if recorded is None:
            return None
        return {"spec_id": spec_id, "definition": {"identity": dict(recorded.identity)}}

    def _definition_of(self, spec_id: str) -> dict[str, Any] | None:
        """The definition route 6 serves for `spec_id`, which a window edit or a whole of
        it reads: the one this double stored, the one the session holds beside its
        `/v2` part, the one its surface's compile stored (with the scope options it
        counts on), a whole's stored definition, else that of its spec block
        (`definition_of`). A dataset held as a `/v2` part with no definition, or one
        this double cannot describe, has none."""
        source = held_sources(self.state).get(spec_id)
        compiled = getattr(self.surface, "definitions", None)
        for stored in (
            self.definitions,
            {spec_id: source.definition} if source is not None and source.definition else {},
            compiled if isinstance(compiled, Mapping) else {},
        ):
            if spec_id in stored:
                return dict(stored[spec_id])
        if spec_id in self.wholes:
            return stored_definition(self.wholes[spec_id])
        block = self._block_of(spec_id)
        if block is None or ANSWER_ENTRY_KEY in block:
            return None
        return definition_of(block)

    def _part_of(self, base: str) -> Mapping[str, Any] | None:
        """The `/v2` part route 4 describes `base` with: the part the session holds for
        it, else the describe of a dataset this double stored or of a held block."""
        source = held_sources(self.state).get(base)
        if source is not None and isinstance(source.answer, Mapping):
            return _reidentified(source.answer, base)
        if base in self.edited:
            return self.edited[base]
        block = self._known().get(base)
        return described(block) if block is not None else None

    async def _whole(self, base: str, whole: Mapping[str, Any]) -> httpx2.Response:
        """Route 5's answer to the whole of `base` (`{base, whole}`): Search's whole of
        the dataset, asked of `surface` with the definition route 6 stores for `base`
        and the scope options route 4 describes it on as active (`{spec_id, definition,
        options, whole}`), which answers under `WHOLE_ANSWER_META_KEY`. A base this double
        cannot describe is refused with route 5's 404."""
        part = self._part_of(base)
        definition = self._definition_of(base)
        if part is None or definition is None:
            return _problem(404, "dataset_unknown", "fix")
        axis = whole["axis"]
        arguments: dict[str, Any] = {
            "spec_id": base,
            "definition": definition,
            "options": active_options(part),
            "whole": dict(whole),
        }
        answer = await self.surface.call_tool(op="resolve_definition", arguments=arguments)
        if answer.is_error:
            return _refused(base, axis, answer.structured_content or {})
        parts = ((answer.meta or {}).get(WHOLE_ANSWER_META_KEY) or {}).get("parts") or []
        if len(parts) != 1:
            # Search answering no one part says nothing of whether the part has a whole.
            return _problem(502, "upstream_error", "fix")
        (answered,) = parts
        spec = answered.get("spec") if answered.get("status") == "definite" else None
        scope_choices = ((spec or {}).get("resolved") or {}).get("scope_choices") or {}
        derived = scope_choices.get("derived")
        if not isinstance(spec, Mapping):
            return _problem(502, "upstream_error", "fix")
        if not isinstance(derived, Mapping):
            # An answer stating no derived whole, as route 5 answering with no `whole`.
            return httpx2.Response(201, json={"id": spec["spec_id"], "kind": "base"})
        held = self._known().get(base) or {}
        self.wholes[spec["spec_id"]] = _with_provider(spec, held, derived)
        return httpx2.Response(
            201, json={"id": spec["spec_id"], "kind": "base", "whole": minted(spec, derived)}
        )


def active_options(part: Mapping[str, Any]) -> list[str]:
    """The scope options `part`, a `/v2` part, states as active, in its order."""
    return [
        str(alternative["id"])
        for alternative in part.get("alternatives") or ()
        if alternative.get("relation") == "scope" and alternative.get("active")
    ]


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


def _refused_edit(base: str, option: str, refusal: Mapping[str, Any]) -> httpx2.Response:
    """Search's refusal to compile `base` on the scope `option`, as data-mcp relays it,
    as route 5's problem: retryable where data-mcp marks it so, else a fix carrying
    Search's code and cause."""
    if refusal.get("retry_mode") == "retry_after_delay":
        return _problem(503, "upstream_unavailable", "retry", detail=refusal.get("message"))
    fix = refusal.get("fix") if isinstance(refusal.get("fix"), Mapping) else {}
    return _problem(
        422,
        refusal.get("upstream_code") or refusal.get("code") or "upstream_error",
        "fix",
        detail=fix.get("detail") or f"{base} is not counted on {option}",
        cause=fix.get("cause") if isinstance(fix.get("cause"), str) else None,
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
    scope record holds no provider choice, that of `part`, the base's held spec block,
    active on that option. A base held as a `/v2` part alone states no such choice."""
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
    dataset, sentence and the options of each scope choice it states, each available
    option it does not count on carrying the ready route 5 edit `{base, options}` that
    stores the dataset counted on it. A block keeping a `/v2` part (`ANSWER_ENTRY_KEY`)
    is described as that part, under the block's spec_id (`_reidentified`)."""
    entry = block.get(ANSWER_ENTRY_KEY)
    if isinstance(entry, Mapping) and entry.get("status") is not None:
        return _reidentified(entry, block["spec_id"])
    choices = ((block.get("resolved") or {}).get("scope_choices") or {}).get("choices") or ()
    alternatives = [
        {
            "relation": "scope",
            "axis": choice["axis"],
            "id": option["option_id"],
            "label": option["label"],
            "active": option["option_id"] == choice["active"],
            "available": (available := _available(option)),
            **(
                {"settled_by": SETTLED_BY.get(choice.get("provenance"), "assumed")}
                if option["option_id"] == choice["active"]
                else {}
            ),
            **(
                {"edit": {"base": block["spec_id"], "options": [option["option_id"]]}}
                if available and option["option_id"] != choice["active"]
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


def _reidentified(part: Mapping[str, Any], spec_id: str) -> dict[str, Any]:
    """`part`, a `/v2` part, describing the dataset `spec_id`: its dataset and the base
    of each ready edit it lists name `spec_id`."""
    copied = json.loads(json.dumps(part))
    held = (copied.get("dataset") or {}).get("id")
    copied["dataset"] = {"id": spec_id, "href": f"/v2/datasets/{spec_id}"}
    for alternative in copied.get("alternatives") or ():
        edit = alternative.get("edit")
        if isinstance(edit, dict) and edit.get("base") == held:
            edit["base"] = spec_id
    return copied


def _available(option: Mapping[str, Any]) -> bool:
    """Whether a spec block's scope option can serve, as a `/v2` alternative states it."""
    return (option.get("availability") or {}).get("status") != "unavailable"


def compiled_answer(
    block: Mapping[str, Any],
    definitions: dict[str, dict[str, Any]],
    *,
    options: Sequence[str] = (),
) -> ToolCallResult:
    """data-mcp's `resolve_definition` answer to a route 5 edit dfo-apis stored as the
    dataset of `block`, a spec block: the route 4 answer describing it (`described`).
    The definition route 6 stores for it (`definition_of`), with the scope `options`
    the edit set, is held in `definitions` by its id, which `Route5Wholes` serves."""
    definition = definition_of(block)
    if options:
        definition["options"] = sorted(options)
    definitions[block["spec_id"]] = definition
    return ToolCallResult(
        is_error=False,
        meta={SEARCH_ANSWER_META_KEY: {"release": RELEASE, "parts": [described(block)]}},
    )


def minted_id(definition: Mapping[str, Any]) -> str:
    """The id route 5 stores `definition`, a version 2 definition, under: one id per
    definition, which no harness code computes."""
    digest = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
    return f"spec_{digest[:32]}"


def definition_of(block: Mapping[str, Any]) -> dict[str, Any]:
    """The definition route 6 stores for the dataset of `block`: its identity where that
    is a version 2 definition, else `stored_definition`'s, beside a digest of the
    version 1 identity's other members (`identity`), so two version 1 datasets whose
    identities `stored_definition` reads alike stay two datasets."""
    identity = (block.get("definition") or {}).get("identity") or {}
    if identity.get("identity_version") == 2:
        return dict(identity)
    unwindowed = {key: value for key, value in identity.items() if key != "requested_window"}
    digest = hashlib.sha256(json.dumps(unwindowed, sort_keys=True).encode()).hexdigest()
    return {**stored_definition(block), "identity": digest[:32]}


def window_copy_id(block: Mapping[str, Any], window: Mapping[str, Any]) -> str:
    """The id route 5 answers the edit setting the window of the dataset of `block` to
    `window`, a version 2 window, with, where no dataset this double knows already is
    that definition."""
    return minted_id({**definition_of(block), "window": dict(window)})


def block_open_axes(resolved: Mapping[str, Any]) -> tuple[OpenEntityAxis, ...]:
    """The entity axes the `resolved` member of a version 1 spec block leaves open, one
    per column, sorted by column: each `role_axis_facts` entry's member count, and the
    members `scope` lists on its axis, the fact's count winning on a flow side; a
    column an entity binds is not open."""
    bound = {entity.get("role") for entity in resolved.get("entities") or ()}
    counts: dict[str, int | None] = {}
    for fact in resolved.get("role_axis_facts") or ():
        if isinstance(role := fact.get("role"), str):
            counts[role] = count(fact.get("member_count"))
    scope = resolved.get("scope") or {}
    if isinstance(axis := scope.get("axis"), str) and (
        axis not in FLOW_ROLE_COLUMNS or counts.get(axis) is None
    ):
        members = scope.get("members")
        counts[axis] = len(members) if isinstance(members, list) else None
    return tuple(
        OpenEntityAxis(column=column, member_count=member_count)
        for column, member_count in sorted(counts.items())
        if column not in bound
    )


def stored_definition(block: Mapping[str, Any]) -> dict[str, Any]:
    """The definition route 6 stores for the dataset of `block`, a spec block, as
    identity version 2: its shape, the parties its identity binds on each role, the
    roles it leaves open, and its window. A version 1 identity keys its roles by role
    column; the definition states each by its public role (`_PUBLIC_ROLE`)."""
    identity = (block.get("definition") or {}).get("identity") or {}
    shape = identity.get("shape") or {}
    window = identity.get("requested_window") or {}
    open_columns = {*(identity.get("open_roles") or ())} | {
        axis.column for axis in block_open_axes(block.get("resolved") or {})
    }
    open_roles = sorted(_PUBLIC_ROLE.get(column, column) for column in open_columns)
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
        "roles": {
            _PUBLIC_ROLE.get(column, column): list(refs)
            for column, refs in (identity.get("entities") or {}).items()
        },
        "window": dataset_window(window),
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


def edited_definition(definition: Mapping[str, Any], edit_set: Mapping[str, Any]) -> dict[str, Any]:
    """The definition route 5 stores for the edit setting `edit_set` (`{window?, unit?}`)
    on a dataset whose definition is `definition`, a version 2 definition: each member
    the edit sets replaces the base's whole."""
    return {**definition, **{key: dict(value) for key, value in edit_set.items()}}


def _unit_node(unit: Mapping[str, Any]) -> tuple[str, str]:
    """The unit node, and its label, a `/v2` part names for `unit`, a route 5 `set.unit`."""
    currency = unit["currency"]
    if unit.get("prices") == "constant":
        return f"Constant{currency}_{unit['base_year']}", f"Constant {unit['base_year']} {currency}"
    return f"Currency{currency}", currency


def edited_part(
    part: Mapping[str, Any], dataset: str, edit_set: Mapping[str, Any]
) -> dict[str, Any]:
    """`part`, the `/v2` part describing an edit's base, as route 4 describes the dataset
    `dataset` the edit setting `edit_set` stores: its window's years as its coverage, the
    unit it sets as its unit name, and no ready edit of the base."""
    edited = _reidentified(part, dataset)
    edited["alternatives"] = [
        alternative for alternative in edited.get("alternatives") or () if "edit" not in alternative
    ]
    window = edit_set.get("window")
    if isinstance(window, Mapping) and window.get("kind") == "range":
        coverage = dict(edited.get("coverage") or {})
        coverage["from"] = max(coverage.get("from") or window["from"], window["from"])
        if window.get("to") is not None:
            coverage["to"] = min(coverage.get("to") or window["to"], window["to"])
        edited["coverage"] = coverage
    unit = edit_set.get("unit")
    if isinstance(unit, Mapping):
        node, label = _unit_node(unit)
        edited["names"] = [
            *(name for name in edited.get("names") or () if name.get("kind") != "unit"),
            {"kind": "unit", "node": node, "label": label, "role": "served"},
        ]
    return edited


class Route5Edits:
    """Route 5's edits of the datasets a `SearchStub` holds, as its `edits` answer them.

    The edit setting a window or a unit (`{base, set}`) on a held dataset stores the
    definition it makes (`edited_definition`) under one id per definition
    (`minted_id`), described as its base's part over that window or in that unit
    (`edited_part`). The edit counting a held dataset on a scope option (`{base,
    options}`) answers with the held dataset `count_on` names for that base and
    option, whose part states that option active (`active_options`). Options that are no list of
    one to six option ids answer 400 `request_invalid` at `/options`, or at the id it
    refuses, and an option the base's part does not offer, or offers as unavailable,
    answers 422 `requested_option_unavailable` at that option, as dfo-apis answers
    (`dfo_apis.v2.scope_edit`). Any other edit is left to the stub, which refuses it."""

    def __init__(self) -> None:
        self.search: SearchStub = SearchStub(edits=self)
        self._counts: dict[tuple[str, str], str] = {}

    def count_on(self, base: str, option: str, counted: str, *, holds: str) -> None:
        """Answer the edit counting the held dataset `base` on the scope `option` with
        `counted`, a held dataset. `base`'s part then offers `option` with its ready edit
        beside `holds`, the option of that axis it counts on, and `counted`'s part
        counts on `option` and offers `holds`."""
        for dataset, active, other in ((base, holds, option), (counted, option, holds)):
            held = self.search.datasets[dataset]
            alternatives = _offering(held.part, dataset, active, other)
            self.search.hold(replace(held, part={**held.part, "alternatives": alternatives}))
        self._counts[base, option] = counted

    def __call__(self, body: Mapping[str, Any]) -> StubDataset | Mapping[str, Any] | None:
        base = self.search.datasets.get(str(body.get("base")))
        if base is None:
            return None
        if set(body) == {"base", "options"}:
            return self._counted(base, body)
        edit_set = body.get("set")
        if not isinstance(edit_set, Mapping) or set(body) != {"base", "set"}:
            return None
        if not edit_set or not set(edit_set) <= {"window", "unit"}:
            return None
        definition = edited_definition(base.definition, edit_set)
        dataset = minted_id(definition)
        return StubDataset(
            part=edited_part(base.part, dataset, edit_set),
            definition=definition,
            made_by=(dict(body),),
        )

    def _counted(self, base: StubDataset, body: Mapping[str, Any]) -> StubDataset | dict[str, Any]:
        """Route 5's answer to the edit counting `base` on `body`'s scope `options`."""
        options = body["options"]
        if not isinstance(options, list) or not 0 < len(options) <= _MAX_OPTIONS:
            return problem(
                400,
                "request_invalid",
                "fix",
                f"options lists 1 to {_MAX_OPTIONS} option ids.",
                pointer="/options",
            )
        offered = {
            str(alternative["id"]): alternative
            for alternative in base.part.get("alternatives") or ()
            if alternative.get("relation") == "scope"
        }
        for index, option in enumerate(options):
            if not isinstance(option, str) or _OPTION_ID.fullmatch(option) is None:
                return problem(
                    400,
                    "request_invalid",
                    "fix",
                    "An option id is <axis>:<value>, such as provider:inclusive.",
                    pointer=f"/options/{index}",
                )
            alternative = offered.get(option)
            if alternative is None or not alternative.get("available", True):
                axes = {str(one.get("axis")) for one in offered.values()}
                cause = (
                    "axis_absent"
                    if option.partition(":")[0] not in axes
                    else "option_unknown"
                    if alternative is None
                    else "option_unavailable"
                )
                return problem(
                    422,
                    "requested_option_unavailable",
                    "fix",
                    f"{option} cannot apply to {base.id}: {cause}.",
                    pointer=f"/options/{index}",
                    cause=cause,
                )
        (option,) = options
        counted = self.search.datasets[self._counts[base.id, option]]
        assert option in active_options(counted.part), counted.part
        return replace(counted, made_by=(*counted.made_by, dict(body)))


# Options one route 5 edit names, at most one per scope axis, and an option id's form.
_MAX_OPTIONS = 6
_OPTION_ID = re.compile(r"^(sector|region|measure_basis|provider|donor|recipient):[A-Za-z0-9_+]+$")


def _offering(part: Mapping[str, Any], base: str, active: str, other: str) -> list[dict[str, Any]]:
    """`part`'s alternatives, the dataset `base`'s, with its scope alternatives on the axis
    of `active` replaced by `active`, the option it counts on, and `other`, offered with
    the ready edit counting `base` on it."""
    axis = active.partition(":")[0]
    kept = [
        dict(alternative)
        for alternative in part.get("alternatives") or ()
        if not (alternative.get("relation") == "scope" and alternative.get("axis") == axis)
    ]
    return [
        *kept,
        {
            "relation": "scope",
            "axis": axis,
            "id": active,
            "label": active.partition(":")[2],
            "active": True,
            "available": True,
            "settled_by": "assumed",
        },
        {
            "relation": "scope",
            "axis": axis,
            "id": other,
            "label": other.partition(":")[2],
            "active": False,
            "available": True,
            "edit": {"base": base, "options": [other]},
        },
    ]


def held_part(
    block: Mapping[str, Any],
    *,
    definition: Mapping[str, Any] | None = None,
    settled: bool = True,
) -> PinSource:
    """The pin source of `block`'s dataset held as a `/v2` part: the route 4 part
    describing it (`described`), its block that part's spec block view keeping the axes
    `block` marks as the planner's (`PLANNER_AXES_BLOCK_KEY`), and `definition`, by
    default the definition route 6 stores for it (`definition_of`)."""
    part = described(block)
    view = spec_block_view(part, part=part)
    if PLANNER_AXES_BLOCK_KEY in block:
        view[PLANNER_AXES_BLOCK_KEY] = list(block[PLANNER_AXES_BLOCK_KEY])
    return PinSource(
        block=view,
        answer=part,
        definition=dict(definition) if definition is not None else definition_of(block),
        settled=settled,
    )


def described_v1(block: Mapping[str, Any]) -> dict[str, Any]:
    """The `/v2` part route 4 describes the dataset of `block`, a recorded version 1 spec
    block, with (`described`), stating too the axes its family varies along and the
    members it counts on each entity axis it leaves open, as the version 1 reader
    (`harness.db.version_1.source`) reads them off the block."""
    part = described(block)
    read = version_1.source(block)
    part["open_axes"] = [
        {"axis": axis.property, "summable": axis.summable} for axis in read.open_axes
    ]
    part["entity_axes"] = [
        {"role": _PUBLIC_ROLE[axis.column], "members": axis.member_count}
        for axis in read.open_entity_axes or ()
        if axis.column in _PUBLIC_ROLE and axis.member_count is not None
    ]
    return part


def v1_block_source(block: Mapping[str, Any]) -> SelectedSource:
    """The source a plan reads off the `/v2` part route 4 describes the dataset of
    `block`, a recorded version 1 spec block, with (`described_v1`), holding the
    definition route 6 stores for it (`definition_of`)."""
    part = described_v1(block)
    return source_from_spec_block(spec_block_view(part, part=part), definition=definition_of(block))
