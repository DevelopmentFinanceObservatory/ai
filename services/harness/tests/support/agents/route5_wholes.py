"""dfo-apis' dataset routes for the planner tests, served from doubles of Search's `whole` request
and of data-mcp's `resolve_definition`.

An edit is stored as dfo-apis stores it, one dataset per definition: under the id of a known dataset
with that definition, otherwise under `minted_id`'s. A windowed definition is the base's with
another window, so two bases over one window are two datasets.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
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
from harness.plan.search.alternatives import SETTLED_AXES_BLOCK_KEY, DatasetWhole
from harness.plan.search.answer import entry_block
from harness.plan.search.envelope import ANSWER_ENTRY_KEY, source_from_spec_block
from harness.plan.search.families import count
from harness.plan.search.groups import (
    WHOLE_COLUMNS,
    block_groups,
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
from testkit import identity_v2, v2_contract
from testkit.harness.data_mcp_definitions import SearchStub, StubDataset, problem
from testkit.stub_transport import StubTransport

SETTLED_BY = {"explicit": "asked", "carried": "carried", "default": "assumed"}

_PUBLIC_ROLE = {"origin": "provider", "destination": "recipient", "observationAbout": "place"}

type Fallback = Callable[[httpx2.Request], Awaitable[httpx2.Response | None]]

_INCLUSIVE_PROVENANCE = "provenance/ONEBilateralAndImputedMultilateral"

_APIS = "http://apis.test"

RELEASE = "a" * 64

WHOLE_ANSWER_META_KEY = "org.one.dfo.test/search_whole"


class Route5Wholes:
    """Routes 4, 5 and 6, served from `surface`, a double of Search's `whole` request, for the parts
    `state` has.

    `posts` has each route 5 body as posted, and `wholes` each whole block `surface` answered. Other
    requests go to `fallback`, and are refused `dataset_unknown` where it answers `None`.
    """

    def __init__(
        self, surface: Any, state: SessionState, *, fallback: Fallback | None = None
    ) -> None:
        self.surface = surface
        self.state = state
        self.fallback = fallback
        self.posts: list[dict[str, Any]] = []
        self.wholes: dict[str, dict[str, Any]] = {}
        self.definitions: dict[str, dict[str, Any]] = {}
        self.edited: dict[str, dict[str, Any]] = {}

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        answer = await self._served(request)
        if answer is None and self.fallback is not None:
            fallen = await self.fallback(request)
            if fallen is not None:
                return fallen
        if answer is None:
            answer = _problem("dataset_unknown")
        v2_contract.check_reply(request.method, request.url.path, answer)
        return answer

    async def _served(self, request: httpx2.Request) -> httpx2.Response | None:  # noqa: PLR0911 -- one answer per route
        body = json.loads(request.content) if request.content else {}
        if request.url.path == "/v2/datasets" and "whole" in body:
            self.posts.append(body)
            return await self._whole(body["base"], body["whole"])
        edits = body.get("set") or {}
        window = edits.get("window") if set(edits) <= {"window", "open_roles"} else None
        if request.url.path == "/v2/datasets" and isinstance(window, Mapping):
            self.posts.append(body)
            return self._windowed(
                str(body.get("base")), window, open_roles=edits.get("open_roles") or ()
            )
        if request.url.path == "/v2/datasets" and set(body) == {"base", "options"}:
            self.posts.append(body)
            return await self._edited(str(body["base"]), body["options"])
        if request.url.path == "/v2/search/resolve" and body.get("base") in self.wholes:
            block = self.wholes[body["base"]]
            return httpx2.Response(200, json=described_answer(described(block)))
        if request.url.path == "/v2/search/resolve" and body.get("base") in self.edited:
            part = self.edited[body["base"]]
            return httpx2.Response(200, json=described_answer(part))
        dataset = request.url.path.removeprefix("/v2/datasets/")
        if request.method == "GET" and dataset in self.wholes:
            definition = self.definitions.get(dataset) or stored_definition(self.wholes[dataset])
            return httpx2.Response(200, json=v2_contract.dataset(dataset, definition=definition))
        compiled = getattr(self.surface, "definitions", None)
        if request.method == "GET" and isinstance(compiled, Mapping) and dataset in compiled:
            return httpx2.Response(
                200, json=v2_contract.dataset(dataset, definition=compiled[dataset])
            )
        if request.method == "GET" and dataset in self.edited:
            definition = self._definition_of(dataset)
            if definition is not None:
                return httpx2.Response(
                    200, json=v2_contract.dataset(dataset, definition=definition)
                )
        return None

    async def _edited(self, base: str, options: Sequence[str]) -> httpx2.Response:
        answer = await self.surface.call_tool(
            op="resolve_definition",
            arguments={"spec_id": base, "scope_options": list(options)},
        )
        if answer.is_error:
            (option,) = options
            return _refused_edit(base, option, answer.structured_content or {})
        parts = ((answer.meta or {}).get(SEARCH_ANSWER_META_KEY) or {}).get("parts") or []
        if len(parts) != 1 or parts[0].get("status") != "definite":
            return _problem("placement_error")
        (part,) = parts
        dataset = part["dataset"]["id"]
        compiled = getattr(self.surface, "definitions", None)
        definition = compiled.get(dataset) if isinstance(compiled, Mapping) else None
        held = (
            stored_id(definition, self._stored(), key=key_of(dataset, definition), fresh=dataset)
            if definition is not None
            else dataset
        )
        if held != dataset:
            # dfo-apis' ids are content-addressed, so the edit answers with a dataset already
            # stored.
            part = self._part_of(held) or _reidentified(part, held)
        self.edited[held] = part
        return v2_contract.dataset_created(held)

    def _windowed(
        self, base: str, window: Mapping[str, Any], *, open_roles: Sequence[str]
    ) -> httpx2.Response:
        block = self._block_of(base)
        stored = self._definition_of(base)
        if block is None or stored is None:
            return _problem("dataset_unknown")
        opened = {"open_roles": list(open_roles)} if open_roles else {}
        definition = {**stored, **opened, "window": dict(window)}
        key = key_of(base, stored)
        spec_id = stored_id(definition, self._stored(), key=key)
        keyed(spec_id, definition, key)
        copy = json.loads(json.dumps(block))
        copy["spec_id"] = spec_id
        copy.setdefault("definition", {}).setdefault("identity", {})
        copy["definition"]["identity"]["requested_window"] = requested_window(window)
        self.wholes.setdefault(spec_id, copy)
        self.definitions.setdefault(spec_id, definition)
        return v2_contract.dataset_created(spec_id)

    def _known(self) -> dict[str, Mapping[str, Any]]:
        known: dict[str, Mapping[str, Any]] = {}
        for spec_id, source in held_sources(self.state).items():
            block = source.spec_block(spec_id)
            if isinstance(block, Mapping):
                known[spec_id] = block
        return {**known, **self.wholes}

    def _stored(self) -> dict[str, dict[str, Any]]:
        held = {
            spec_id: dict(source.definition)
            for spec_id, source in held_sources(self.state).items()
            if source.definition and source.definition.get("identity_version") == 2
        }
        stored = {
            spec_id: dict(identity)
            for spec_id, block in self._known().items()
            if isinstance(identity := (block.get("definition") or {}).get("identity"), Mapping)
            and identity.get("identity_version") == 2
        }
        return {**held, **stored, **self.definitions}

    def _block_of(self, spec_id: str) -> Mapping[str, Any] | None:
        block = self._known().get(spec_id)
        if block is not None:
            return block
        recorded = recorded_identity(spec_id) or load_log(self.state).recorded_definition(spec_id)
        if recorded is None:
            return None
        return {"spec_id": spec_id, "definition": {"identity": dict(recorded.identity)}}

    def _definition_of(self, spec_id: str) -> dict[str, Any] | None:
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
        source = held_sources(self.state).get(base)
        if source is not None and isinstance(source.answer, Mapping):
            return _reidentified(source.answer, base)
        if base in self.edited:
            return self.edited[base]
        block = self._known().get(base)
        return described(block) if block is not None else None

    async def _whole(self, base: str, whole: Mapping[str, Any]) -> httpx2.Response:
        part = self._part_of(base)
        definition = self._definition_of(base)
        if part is None or definition is None:
            return _problem("dataset_unknown")
        arguments: dict[str, Any] = {
            "spec_id": base,
            "definition": definition,
            "options": active_options(part),
            "whole": dict(whole),
        }
        answer = await self.surface.call_tool(op="resolve_definition", arguments=arguments)
        if answer.is_error:
            return _refused(base, whole["axis"], answer.structured_content or {})
        parts = ((answer.meta or {}).get(WHOLE_ANSWER_META_KEY) or {}).get("parts") or []
        if len(parts) != 1:
            # Search answering no one part says nothing of whether the part has a whole.
            return _problem("placement_error")
        (answered,) = parts
        spec = answered.get("spec") if answered.get("status") == "definite" else None
        scope_choices = ((spec or {}).get("resolved") or {}).get("scope_choices") or {}
        derived = scope_choices.get("derived")
        if not isinstance(spec, Mapping):
            return _problem("placement_error")
        if not isinstance(derived, Mapping):
            return v2_contract.dataset_created(spec["spec_id"])
        held = self._known().get(base) or {}
        self.wholes[spec["spec_id"]] = _with_provider(spec, held, derived)
        return v2_contract.dataset_created(
            spec["spec_id"], whole={**minted(spec, derived), "axis": whole["axis"]}
        )


def described_answer(part: Mapping[str, Any]) -> dict[str, Any]:
    return v2_contract.search_answer(part, release=RELEASE)


def active_options(part: Mapping[str, Any]) -> list[str]:
    return [
        str(alternative["id"])
        for alternative in part.get("alternatives") or ()
        if alternative.get("relation") == "scope" and alternative.get("active")
    ]


def _refused(base: str, axis: str, refusal: Mapping[str, Any]) -> httpx2.Response:
    """Search's refusal of a whole request as route 5's problem: retryable where data-mcp marks it
    so, otherwise a fix with each offered option as a ready whole edit.
    """
    if refusal.get("retry_mode") == "retry_after_delay":
        return _problem("upstream_unavailable", detail=refusal.get("message"))
    fix = refusal.get("fix") if isinstance(refusal.get("fix"), Mapping) else {}
    offered = [
        item
        for item in fix.get("alternatives") or ()
        if isinstance(item, Mapping)
        and isinstance(item.get("ref"), str)
        and isinstance(item.get("label"), str)
    ]
    return _problem(
        str(refusal.get("upstream_code") or refusal["code"]),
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
    if refusal.get("retry_mode") == "retry_after_delay":
        return _problem("upstream_unavailable", detail=refusal.get("message"))
    fix = refusal.get("fix") if isinstance(refusal.get("fix"), Mapping) else {}
    return _problem(
        str(refusal.get("upstream_code") or refusal["code"]),
        detail=fix.get("detail") or f"{base} is not counted on {option}",
        cause=fix.get("cause") if isinstance(fix.get("cause"), str) else None,
    )


def _problem(
    code: str,
    *,
    detail: str | None = None,
    cause: str | None = None,
    alternatives: list[dict[str, Any]] | None = None,
) -> httpx2.Response:
    stated = {"detail": detail, "cause": cause, "alternatives": alternatives}
    return v2_contract.problem_response(code, **{k: v for k, v in stated.items() if v})


def _with_provider(
    whole: Mapping[str, Any], part: Mapping[str, Any], derived: Mapping[str, Any]
) -> dict[str, Any]:
    """`whole` stating the provider choice `derived` says it counts on, since route 4 lists every
    option of each rule axis. Where `whole` has no provider choice it takes that of `part`, the
    base's spec block. A base known as a `/v2` part alone has none to give.
    """
    copied = json.loads(json.dumps(whole))
    provider = (derived.get("whole") or {}).get("provider")
    scope = (copied.get("resolved") or {}).get("scope_choices")
    choices = (scope or {}).get("choices") or []
    if not isinstance(provider, str) or any(c["axis"] == "flow_scope" for c in choices):
        return copied
    stated = ((part.get("resolved") or {}).get("scope_choices") or {}).get("choices") or ()
    held = next((c for c in stated if c["axis"] == "flow_scope"), None)
    if held is None or scope is None:
        return copied
    scope["choices"] = [*choices, {**held, "active": provider, "provenance": "default"}]
    return copied


def minted(block: Mapping[str, Any], derived: Mapping[str, Any]) -> dict[str, Any]:
    axis = derived["axis"]
    option_id = derived["whole"]["option_id"]
    if axis == "flow_scope":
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
    return DatasetWhole.of(minted(block, block["resolved"]["scope_choices"]["derived"]))


def described(block: Mapping[str, Any]) -> dict[str, Any]:
    """The `/v2` part route 4 describes the dataset of `block` with. A block with a `/v2` part is
    described as that part, under the block's spec_id.

    A version 1 block is described as a converted conversation has it. Its named sets are left out
    where `harness.db.version_1.source` refuses them. The part names no measure, so a caller
    describing the block's measure adds it.
    """
    entry = block.get(ANSWER_ENTRY_KEY)
    if isinstance(entry, Mapping) and entry.get("status") is not None:
        return _reidentified(entry, block["spec_id"])
    # `converted_blocks` imports this module, so it is imported here.
    from ..pipeline.converted_blocks import described_part  # noqa: PLC0415

    readable = block
    try:
        version_1.source(block)
    except ValueError:
        resolved = {k: v for k, v in block["resolved"].items() if k != "entity_groups"}
        readable = {**block, "resolved": resolved}
    part = described_part(readable)
    coverage = (block.get("resolved") or {}).get("coverage") or {}
    window = coverage.get("window") or {}
    return {
        **part,
        "dataset": {"id": block["spec_id"], "href": f"/v2/datasets/{block['spec_id']}"},
        # Route 4 counts the members of every part, which a version 1 block may not state.
        "members": {"count": part["members"].get("served", 1), **part["members"]},
        "coverage": {
            **part["coverage"],
            "from": window.get("start_year"),
            "to": window.get("end_year"),
            "rows": coverage.get("observation_count", 1 if coverage.get("has_data") else 0),
        },
        "alternatives": _scope_alternatives(block),
        **({"assumptions": widened} if (widened := _widened_codes(block)) else {}),
    }


def _widened_codes(block: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The `expanded_to_children` assumption of each slot of `block` whose named codes the code
    index widened, as `harness.plan.search.families.definition_slot_codes` reads it.
    """
    assumptions = []
    for slot in (block.get("resolved") or {}).get("slots") or ():
        prop = ((slot.get("key") or {}).get("property") or {}).get("ref")
        added = [
            {"id": code["ref"], "label": code.get("label") or code["ref"]}
            for code in (slot.get("expansion") or {}).get("added") or ()
            if isinstance(code.get("ref"), str)
        ]
        if isinstance(prop, str) and added:
            assumptions.append(
                {"code": "expanded_to_children", "about": f"how:{prop}", "value": added}
            )
    return assumptions


def _scope_alternatives(block: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The options of each scope choice of `block` as `/v2` `scope` alternatives. An option that
    cannot serve gives its availability `code` as its `reason`. An available one it does not
    count on has the ready route 5 edit.
    """
    choices = ((block.get("resolved") or {}).get("scope_choices") or {}).get("choices") or ()
    alternatives = []
    for choice in choices:
        for option in choice.get("options") or ():
            active = option["option_id"] == choice["active"]
            available = _available(option)
            availability = option.get("availability") or {}
            alternative: dict[str, Any] = {
                "relation": "scope",
                "axis": choice["axis"],
                "id": option["option_id"],
                "label": option["label"],
                "active": active,
                "available": available,
            }
            if active:
                alternative["settled_by"] = SETTLED_BY.get(choice.get("provenance"), "assumed")
            if not available and isinstance(code := availability.get("code"), str):
                alternative["reason"] = code
                params = {
                    key: value
                    for key, value in (availability.get("detail") or {}).items()
                    if isinstance(value, str)
                }
                if params:
                    alternative["params"] = params
            if available and not active:
                alternative["edit"] = {"base": block["spec_id"], "options": [option["option_id"]]}
            alternatives.append(alternative)
    return alternatives


def _reidentified(part: Mapping[str, Any], spec_id: str) -> dict[str, Any]:
    copied = json.loads(json.dumps(part))
    held = (copied.get("dataset") or {}).get("id")
    copied["dataset"] = {"id": spec_id, "href": f"/v2/datasets/{spec_id}"}
    for alternative in copied.get("alternatives") or ():
        edit = alternative.get("edit")
        if isinstance(edit, dict) and edit.get("base") == held:
            edit["base"] = spec_id
    return copied


def _available(option: Mapping[str, Any]) -> bool:
    return (option.get("availability") or {}).get("status") != "unavailable"


def compiled_answer(
    block: Mapping[str, Any],
    definitions: dict[str, dict[str, Any]],
    *,
    options: Sequence[str] = (),
) -> ToolCallResult:
    """data-mcp's `resolve_definition` answer to an edit stored as the dataset of `block`, counted
    on the scope `options`. The definition is put in `definitions` under the id dfo-apis stores
    it by.
    """
    counted = counted_on(block, options)
    definition, key = _definition(counted), dataset_key(counted)
    dataset = stored_id(definition, definitions, key=key, fresh=str(block["spec_id"]))
    keyed(dataset, definition, key)
    definitions[dataset] = definition
    part = with_measure(described({**block, "spec_id": dataset}), block)
    return ToolCallResult(
        is_error=False,
        meta={SEARCH_ANSWER_META_KEY: described_answer(part)},
    )


def counted_on(block: Mapping[str, Any], options: Sequence[str]) -> dict[str, Any]:
    copied = json.loads(json.dumps(block))
    by_axis = {option.partition(":")[0]: option for option in options}
    choices = ((copied.get("resolved") or {}).get("scope_choices") or {}).get("choices") or ()
    for choice in choices:
        if choice.get("axis") in by_axis:
            choice["active"] = by_axis[choice["axis"]]
    return copied


def with_measure(part: dict[str, Any], block: Mapping[str, Any]) -> dict[str, Any]:
    """`part` naming its measure by `block`'s `measure_label`, only where the block offers other
    measures. Otherwise the planner's words name its retrieval. A measure already named is kept.
    """
    resolved = block.get("resolved") or {}
    label = resolved.get("measure_label")
    names = part.get("names") or []
    if (
        not resolved.get("alternative_measures")
        or not isinstance(label, str)
        or any(name.get("kind") == "measure" for name in names)
    ):
        return part
    part["names"] = [{"kind": "measure", "label": label, "origin": "assumed"}, *names]
    return part


# Must match the members `dfo_apis.stores.specs.v2.canonical_projection` canonicalises before the
# dataset's id is minted.
_DEFINITION_MEMBERS = (
    "identity_version",
    "shape",
    "family",
    "party_totals",
    "roles",
    "open_roles",
    "window",
    "unit",
    "facets",
)

# This double's key of each dataset derived from a version 1 block. A version 1 identity has members
# no version 2 definition states, so the key tells apart two datasets whose definitions
# `stored_definition` reads alike. It enters only the ids this double mints and matches.
_KEYS: dict[tuple[str, str], str] = {}


def canonical(definition: Mapping[str, Any]) -> dict[str, Any]:
    return {
        member: definition[member]
        for member in _DEFINITION_MEMBERS
        if member in definition and definition[member] not in ({}, [], None)
    }


def _held_as(dataset: str, definition: Mapping[str, Any]) -> tuple[str, str]:
    return dataset, json.dumps(canonical(definition), sort_keys=True)


def keyed(dataset: str, definition: Mapping[str, Any], key: str | None) -> None:
    if key is not None:
        _KEYS[_held_as(dataset, definition)] = key


def key_of(dataset: str, definition: Mapping[str, Any]) -> str | None:
    return _KEYS.get(_held_as(dataset, definition))


def dataset_id(block: Mapping[str, Any]) -> str:
    return minted_id(_definition(block), key=dataset_key(block))


def minted_id(definition: Mapping[str, Any], *, key: str | None = None) -> str:
    """The id route 5 stores a new `definition` under: a digest of its canonical members, and of
    `key` where the dataset has one. No harness code computes it.
    """
    members = {**canonical(definition), **({"key": key} if key is not None else {})}
    digest = hashlib.sha256(json.dumps(members, sort_keys=True).encode())
    return f"spec_{digest.hexdigest()[:32]}"


def edited_id(dataset: str, definition: Mapping[str, Any], *, window: Mapping[str, Any]) -> str:
    return minted_id({**definition, "window": dict(window)}, key=key_of(dataset, definition))


def stored_id(
    definition: Mapping[str, Any],
    known: Mapping[str, Mapping[str, Any]],
    *,
    key: str | None = None,
    fresh: str | None = None,
) -> str:
    """The id route 5 answers an edit or compile with: that of the first dataset of `known` with the
    same canonical definition and key, otherwise `fresh`.
    """
    wanted = canonical(definition)
    return next(
        (
            dataset
            for dataset, held in known.items()
            if canonical(held) == wanted and key_of(dataset, held) == key
        ),
        fresh if fresh is not None else minted_id(definition, key=key),
    )


def definition_of(block: Mapping[str, Any]) -> dict[str, Any]:
    definition = _definition(block)
    if isinstance(spec_id := block.get("spec_id"), str):
        keyed(spec_id, definition, dataset_key(block))
    return definition


def _definition(block: Mapping[str, Any]) -> dict[str, Any]:
    identity = (block.get("definition") or {}).get("identity") or {}
    if identity.get("identity_version") == 2:
        return dict(identity)
    return stored_definition(block)


def dataset_key(block: Mapping[str, Any]) -> str | None:
    """A digest of a version 1 identity's members other than its window, and of the scope options
    the block counts on. It keeps apart two datasets `stored_definition` reads alike. A version 2
    identity states the whole definition, so it has no key.
    """
    identity = (block.get("definition") or {}).get("identity") or {}
    if identity.get("identity_version") == 2:
        return None
    unwindowed = {key: value for key, value in identity.items() if key != "requested_window"}
    choices = ((block.get("resolved") or {}).get("scope_choices") or {}).get("choices") or ()
    counted = sorted(str(choice.get("active")) for choice in choices if choice.get("active"))
    keyed_on = {"identity": unwindowed, "counted_on": counted} if counted else unwindowed
    return hashlib.sha256(json.dumps(keyed_on, sort_keys=True).encode()).hexdigest()[:32]


def window_copy_id(block: Mapping[str, Any], window: Mapping[str, Any]) -> str:
    return minted_id({**_definition(block), "window": dict(window)}, key=dataset_key(block))


def block_open_axes(resolved: Mapping[str, Any]) -> tuple[OpenEntityAxis, ...]:
    """The entity axes a version 1 spec block leaves open, sorted by column. The fact's member count
    wins over `scope`'s on a flow side, and a column an entity binds is not open.
    """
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
    """The definition route 6 stores for the dataset of `block`, as identity version 2. A version 1
    identity keys its roles by role column, and the definition by public role.
    """
    identity = (block.get("definition") or {}).get("identity") or {}
    shape = identity.get("shape") or {}
    window = identity.get("requested_window") or {}
    open_columns = {*(identity.get("open_roles") or ())} | {
        axis.column for axis in block_open_axes(block.get("resolved") or {})
    }
    open_roles = sorted(_PUBLIC_ROLE.get(column, column) for column in open_columns)
    # The schema requires a shape stating a measure, population type, stat type, qualifier or
    # denominator, so a block whose identity states none is read as `amount`.
    shape: dict[str, Any] = {
        key: value
        for key, value in (
            ("population_type", shape.get("population_type")),
            ("measure", shape.get("measured_property")),
            ("stat_type", shape.get("stat_type")),
            ("measurement_qualifier", shape.get("measurement_qualifier")),
        )
        if isinstance(value, str)
    } or {"measure": "amount"}
    for binding in _active_bindings(block, "shape"):
        shape["measure"] = binding["measured_property"]
    if slots := definition_slots(block):
        shape["slots"] = slots
    definition: dict[str, Any] = identity_v2.made(
        shape=shape,
        roles={
            _PUBLIC_ROLE.get(column, column): list(refs)
            for column, refs in (identity.get("entities") or {}).items()
        },
        window=dataset_window(window),
    )
    if open_roles:
        definition["open_roles"] = open_roles
    facets = identity.get("facets") or {}
    # A version 1 identity requesting its unit is the dataset in that unit.
    request = (facets.get("unit") or {}).get("request")
    if isinstance(request, Mapping):
        definition["unit"] = dict(request)
    bound = {
        facet: public
        for facet in ("provenance", "measurement_method")
        if isinstance(binding := facets.get(facet), Mapping)
        and isinstance(public := _public_binding(binding), str | dict)
        and not (isinstance(public, dict) and "set" not in public)
    }
    if any(binding["scope"] == "inclusive" for binding in _active_bindings(block, "provider")):
        bound["provenance"] = _INCLUSIVE_PROVENANCE
    if bound:
        definition["facets"] = bound
    return definition


def _active_bindings(block: Mapping[str, Any], kind: str) -> list[Mapping[str, Any]]:
    choices = ((block.get("resolved") or {}).get("scope_choices") or {}).get("choices") or ()
    return [
        binding
        for choice in choices
        for option in choice.get("options") or ()
        if option.get("option_id") == choice.get("active")
        and (binding := option.get("binding") or {}).get("kind") == kind
    ]


def definition_slots(block: Mapping[str, Any]) -> dict[str, Any]:
    identity = (block.get("definition") or {}).get("identity") or {}
    slots: dict[str, Any] = {}
    for slot in identity.get("slots") or ():
        prop, binding = slot.get("property"), slot.get("binding") or {}
        if isinstance(prop, str) and (public := _public_binding(binding)) is not None:
            slots[prop] = public
    for binding in _active_bindings(block, "slot"):
        refs = list(binding.get("refs") or ())
        if binding.get("state") == "set":
            slots[binding["slot"]] = {"set": refs}
        elif refs:
            slots[binding["slot"]] = refs[0]
    for binding in _active_bindings(block, "shape"):
        if netting := binding.get("netting_basis"):
            slots["nettingBasis"] = netting
        else:
            slots.pop("nettingBasis", None)
    return slots


def _public_binding(binding: Mapping[str, Any]) -> Any:
    match binding.get("state"):
        case "value":
            return binding.get("ref")
        case "exact":
            return {"exact": binding.get("ref")}
        case "set":
            return {"set": list(binding.get("refs") or ())}
        case "absent":
            return {"absent": True}
    return None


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
    """The label of the named set `block` binds on `column`, or `None`. It is read as it stands,
    since a set naming a class of party this release does not know is still posted by its label.
    """
    if version_1.is_block(block):
        groups = (block.get("resolved") or {}).get("entity_groups") or {}
        label = (groups.get(column) or {}).get("label")
        return label if isinstance(label, str) else None
    try:
        groups = block_groups(block)
    except ValueError:
        return None
    return next((group.label for group in groups if group.role == column), None)


@asynccontextmanager
async def route5_wholes(
    surface: Any, state: SessionState, *, fallback: Fallback | None = None
) -> AsyncIterator[Route5Wholes]:
    """Install a process dfo-apis client serving route 5 from `surface` (`Route5Wholes`), removed on
    exit. A client a test installed stands, and then nothing is served from `surface`.
    """
    served = Route5Wholes(surface, state, fallback=fallback)
    if record_lookup_client() is not None:
        yield served
        return
    set_record_lookup(
        LiveApisClient(
            base_url=_APIS,
            transport=StubTransport(served.handle, apis=_APIS),
            max_attempts=1,
        )
    )
    try:
        yield served
    finally:
        await reset_record_lookup()


async def through_route5(surface: Any, state: SessionState, answer: Awaitable[Any]) -> Any:
    async with route5_wholes(surface, state):
        return await answer


def edited_definition(definition: Mapping[str, Any], edit_set: Mapping[str, Any]) -> dict[str, Any]:
    return {**definition, **{key: dict(value) for key, value in edit_set.items()}}


def _unit_node(unit: Mapping[str, Any]) -> tuple[str, str]:
    currency = unit["currency"]
    if unit.get("prices") == "constant":
        return f"Constant{currency}_{unit['base_year']}", f"Constant {unit['base_year']} {currency}"
    return f"Currency{currency}", currency


def edited_part(
    part: Mapping[str, Any], dataset: str, edit_set: Mapping[str, Any]
) -> dict[str, Any]:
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
            {"kind": "unit", "node": node, "label": label, "origin": "served"},
        ]
    return edited


class Route5Edits:
    """Route 5's edits of the datasets a `SearchStub` has, as its `edits` answer them.

    A window or unit edit stores one dataset per definition. An options edit answers with the
    dataset `count_on` names. Bad options answer 400 `request_invalid`, and an option not offered or
    unavailable 422 `requested_option_unavailable`, as dfo-apis answers. The stub refuses any other
    edit.
    """

    def __init__(self) -> None:
        self.search: SearchStub = SearchStub(edits=self)
        self._counts: dict[tuple[str, str], str] = {}

    def count_on(self, base: str, option: str, counted: str, *, holds: str) -> None:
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
        key = key_of(base.id, base.definition)
        dataset = stored_id(
            definition,
            {held.id: held.definition for held in self.search.datasets.values()},
            key=key,
        )
        keyed(dataset, definition, key)
        held = self.search.datasets.get(dataset)
        if held is not None:
            return replace(held, made_by=(*held.made_by, dict(body)))
        return StubDataset(
            part=edited_part(base.part, dataset, edit_set),
            definition=definition,
            made_by=(dict(body),),
        )

    def _counted(self, base: StubDataset, body: Mapping[str, Any]) -> StubDataset | dict[str, Any]:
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
                    "An option id is <axis>:<value>, such as flow_scope:inclusive.",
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


_MAX_OPTIONS = 6
_OPTION_ID = re.compile(r"^(sector|region|measure_basis|provider|donor|recipient):[A-Za-z0-9_+]+$")


def _offering(part: Mapping[str, Any], base: str, active: str, other: str) -> list[dict[str, Any]]:
    """`part`'s alternatives with those on the scope axis of `active` replaced by `active` and
    `other`, which gets the ready edit counting `base` on it.
    """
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
    part = described(block)
    view = entry_block(part)
    for key in (PLANNER_AXES_BLOCK_KEY, SETTLED_AXES_BLOCK_KEY):
        if key in block:
            view[key] = json.loads(json.dumps(block[key]))
    return PinSource(
        block=view,
        answer=part,
        definition=dict(definition) if definition is not None else definition_of(block),
        settled=settled,
    )


def v1_block_source(block: Mapping[str, Any]) -> SelectedSource:
    part = described(block)
    return source_from_spec_block(entry_block(part), definition=definition_of(block))


class CompilesAmong:
    """A tool surface whose `resolve_definition` applies an edit of scope options to one of
    `blocks`, recording each call's arguments in `calls`. It answers with the first of `blocks`
    that shares the edited block's scope base and counts on the resulting options.
    """

    def __init__(self, *blocks: Mapping[str, Any]) -> None:
        self.blocks = blocks
        self.calls: list[Mapping[str, Any]] = []
        self.definitions: dict[str, dict[str, Any]] = {}

    async def list_tools(self) -> list[Any]:
        return []

    @staticmethod
    def _counted_on(block: Mapping[str, Any]) -> tuple[str, dict[str, str]]:
        scope = block["resolved"]["scope_choices"]
        return scope["base"]["spec_id"], {c["axis"]: c["active"] for c in scope["choices"]}

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        assert op == "resolve_definition", op
        self.calls.append(arguments)
        edited = next(b for b in self.blocks if b["spec_id"] == arguments["spec_id"])
        base, actives = self._counted_on(edited)
        options = arguments["scope_options"]
        wanted = (base, {**actives, **{o.partition(":")[0]: o for o in options}})
        block = next(
            b
            for b in self.blocks
            if (b["resolved"].get("scope_choices") or {}).get("base")
            and self._counted_on(b) == wanted
        )
        return compiled_answer(block, self.definitions, options=options)
