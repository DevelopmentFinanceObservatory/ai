"""Search answers for a share of US health aid in the US donor total, each input
carrying a measure-basis scope choice, for the tests of putting a calculation's
inputs on one basis (`harness.agents.planner.submit.alignment.bases`)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.plan.search.groups import open_side_column
from harness.plan.search.scope_choices import option_axis

from ..cards.turn_records import (
    switchable_scope,
)
from .route5_wholes import WHOLE_ANSWER_META_KEY, block_open_axes, compiled_answer, described_answer

_FRANCE_KENYA = json.loads(
    (
        Path(__file__).parents[4]
        / "data-mcp"
        / "tests"
        / "fixtures"
        / "definitions"
        / "resolve_aid_france_kenya.json"
    ).read_text()
)["parts"][0]["spec"]


def searched_answer(
    part: Mapping[str, Any], definitions: dict[str, dict[str, Any]]
) -> ToolCallResult:
    """data-mcp's `search` answer whose one part is `part`, a resolve-route part
    (`{status, spec}`): for a `definite` one, the route 4 part describing its spec block
    with its stored definition in `definitions` (`compiled_answer`); for a `candidates`
    one, the part offering `HEALTH` and `TOTAL` with neither chosen."""
    if part.get("status") == "definite":
        return compiled_answer(part["spec"], definitions)
    assert part["status"] == "candidates", part
    answered = {
        "index": 0,
        "status": "candidates",
        "question": "US total ODA",
        "names": [],
        "alternatives": [],
        "candidates": [
            {"dataset": {"id": dataset, "href": f"/v2/datasets/{dataset}"}}
            for dataset in (HEALTH, TOTAL)
        ],
        "candidates_total": 2,
    }
    return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: described_answer(answered)})


HEALTH = f"spec_{'1' * 32}"
TOTAL = f"spec_{'2' * 32}"
TOTAL_GROSS = f"spec_{'3' * 32}"
TOTAL_NET = f"spec_{'4' * 32}"
HEALTH_GROSS = f"spec_{'a' * 32}"

# The spec_id Search answers the US donor total under, by the basis posted.
_COMPILED = {"measure_basis:gross": TOTAL_GROSS, "measure_basis:net": TOTAL_NET}


def basis_block(
    spec_id: str,
    *,
    narrow: bool,
    active: str,
    provenance: str = "default",
    gross: str = "available",
) -> dict[str, Any]:
    """Search's France-to-Kenya aid block under `spec_id`, carrying the scope
    choices of a part counted as `active` by `provenance`: US health aid on
    the CRS when `narrow`, else the US donor total, whose part binds no
    sector and no recipient, and compiles to that identity, and offers gross
    disbursements as `gross`."""
    scope = switchable_scope()
    base = f"{spec_id}_base"
    scope["id"] = scope["base"]["spec_id"] = base
    scope["compiled"]["spec_id"] = spec_id
    for record in ("base", "compiled"):
        scope[record]["identity"]["shape"]["population_type"] = "FinancialFlow"
    if not narrow:
        identity = scope["base"]["identity"]
        identity["slots"] = [s for s in identity["slots"] if s["property"] != "crsPurpose"]
        identity["entities"] = {"origin": ["country/USA"]}
        scope["compiled"]["identity"] = json.loads(json.dumps(identity))
        scope["choices"] = [c for c in scope["choices"] if c["axis"] == "measure_basis"]
        scope["entries"] = []
    for choice in scope["choices"]:
        choice["id"] = f"{base}:{choice['axis']}"
    basis = next(c for c in scope["choices"] if c["axis"] == "measure_basis")
    basis["active"], basis["provenance"] = active, provenance
    for option in basis["options"]:
        option["availability"] = {"status": "available", "detail": {}}
        if option["option_id"] == "measure_basis:gross" and gross == "unavailable":
            option["availability"] = {
                "status": "unavailable",
                "code": "basis_not_published",
                "detail": {},
            }
    if provenance != "default":
        scope["entries"] = [
            *scope["entries"],
            {
                "axis": "measure_basis",
                "option_id": active,
                "provenance": provenance,
                "origin": {"kind": "text", "text": "net", "start": 0, "end": 3}
                if provenance == "explicit"
                else {"kind": "choice", "choice_id": basis["id"]},
            },
        ]
    return {
        **_FRANCE_KENYA,
        "spec_id": spec_id,
        "definition": {
            **_FRANCE_KENYA["definition"],
            "identity": scope["compiled"]["identity"],
        },
        "resolved": {**_FRANCE_KENYA["resolved"], "scope_choices": scope},
    }


class BasisCompiles:
    """A tool surface whose `resolve_definition` compiles the US donor total on the
    measure basis option posted (route 5's `{base, options}`), gross disbursements as
    `TOTAL_GROSS` and net as `TOTAL_NET`, or US health aid (`HEALTH`) as `HEALTH_GROSS`,
    answering the route 4 part describing it
    with its stored definition in `definitions` (`compiled_answer`), and whose
    `search` answers `searched` (`searched_answer`), by default the US donor total as
    `TOTAL`, counted as grant equivalents by default, or refuses with `search_refusal`
    when given,
    recording each call's tool and arguments in `calls`."""

    def __init__(
        self,
        *,
        searched: Mapping[str, Any] | None = None,
        search_refusal: Mapping[str, Any] | None = None,
    ) -> None:
        self.calls: list[Mapping[str, Any]] = []
        self.tools: list[str] = []
        self.definitions: dict[str, dict[str, Any]] = {}
        self.searched = searched or {
            "status": "definite",
            "spec": basis_block(TOTAL, narrow=False, active="measure_basis:grant_equivalent"),
        }
        self.search_refusal = search_refusal

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        self.calls.append(arguments)
        self.tools.append(op)
        if op == "search" and self.search_refusal is not None:
            return ToolCallResult(is_error=True, structured_content=dict(self.search_refusal))
        if op == "search":
            return searched_answer(self.searched, self.definitions)
        assert op == "resolve_definition", op
        (basis,) = [o for o in arguments["scope_options"] if option_axis(o) == "measure_basis"]
        narrow = arguments["spec_id"] == HEALTH
        compiled = HEALTH_GROSS if narrow else _COMPILED[basis]
        block = basis_block(compiled, narrow=narrow, active=basis)
        for choice in block["resolved"]["scope_choices"]["choices"]:
            choice["provenance"] = "explicit"
        return compiled_answer(block, self.definitions, options=arguments["scope_options"])


# The spec_id Search answers the US donor total under counting bilateral flows
# alone, compiled from `TOTAL` (`ProviderCompiles`).
TOTAL_BILATERAL = f"spec_{'5' * 32}"

_PROVIDER_LABELS = {
    "flow_scope:bilateral": "bilateral aid only",
    "flow_scope:inclusive": "bilateral plus imputed multilateral aid",
}
# The labels of the scopes a published DAC1 total holds, offered beside
# `_PROVIDER_LABELS` on a block holding one active.
_PUBLISHED_PROVIDER_LABELS = {
    "flow_scope:contributions": "bilateral plus core contributions to multilaterals",
    "flow_scope:multilateral": "core contributions to multilaterals",
}


def provider_block(
    spec_id: str,
    *,
    narrow: bool,
    active: str,
    provenance: str = "default",
    basis: str = "measure_basis:gross",
    bilateral: str = "available",
) -> dict[str, Any]:
    """`basis_block` counted gross by default as `basis`, carrying a provider
    choice counted as `active` by `provenance`, its bilateral option `bilateral`,
    as dfo-apis writes the provider axis (`ProviderBinding`). It offers the
    bilateral and inclusive scopes, and `active` beside them where it is a
    published total's (`_PUBLISHED_PROVIDER_LABELS`)."""
    labels = {**_PROVIDER_LABELS}
    if active in _PUBLISHED_PROVIDER_LABELS:
        labels[active] = _PUBLISHED_PROVIDER_LABELS[active]
    block = basis_block(spec_id, narrow=narrow, active=basis)
    scope = block["resolved"]["scope_choices"]
    scope["choices"].append(
        {
            "id": f"{scope['id']}:flow_scope",
            "axis": "flow_scope",
            "rule": "provider_scope",
            "provenance": provenance,
            "active": active,
            "options": [
                {
                    "option_id": option_id,
                    "label": label,
                    "binding": {"kind": "provider", "scope": option_id.split(":")[1]},
                    "availability": (
                        {"status": "unavailable", "code": "provider_not_offered", "detail": {}}
                        if option_id == "flow_scope:bilateral" and bilateral == "unavailable"
                        else {"status": "available", "detail": {}}
                    ),
                }
                for option_id, label in labels.items()
            ],
        }
    )
    if provenance == "explicit":
        scope["entries"] = [
            *scope["entries"],
            {
                "axis": "flow_scope",
                "option_id": active,
                "provenance": "explicit",
                "origin": {"kind": "text", "text": "aid", "start": 0, "end": 3},
            },
        ]
    return block


# The spec_id Search answers the US donor total under counting bilateral flows
# alone gross, compiled from `TOTAL` on both axes in one resubmit
# (`ProviderCompiles`).
TOTAL_GROSS_BILATERAL = f"spec_{'6' * 32}"


class ProviderCompiles:
    """A tool surface whose `resolve_definition` compiles the US donor total on the
    provider option posted (route 5's `{base, options}`), bilateral flows alone as
    `TOTAL_BILATERAL`, or as `TOTAL_GROSS_BILATERAL` when the edit also posts gross
    disbursements, answering the route 4 part describing it with its stored
    definition in `definitions` (`compiled_answer`), and recording each call's
    arguments in `calls`."""

    def __init__(self) -> None:
        self.calls: list[Mapping[str, Any]] = []
        self.definitions: dict[str, dict[str, Any]] = {}

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        assert op == "resolve_definition", op
        self.calls.append(arguments)
        options = arguments["scope_options"]
        (provider,) = [o for o in options if option_axis(o) == "flow_scope"]
        assert provider == "flow_scope:bilateral", provider
        basis = [o for o in options if option_axis(o) == "measure_basis"]
        assert basis in ([], ["measure_basis:gross"]), basis
        spec_id = TOTAL_GROSS_BILATERAL if basis else TOTAL_BILATERAL
        block = provider_block(spec_id, narrow=False, active=provider)
        posted = {option_axis(o) for o in options}
        for choice in block["resolved"]["scope_choices"]["choices"]:
            if choice["axis"] in posted:
                choice["provenance"] = "explicit"
        return compiled_answer(block, self.definitions, options=arguments["scope_options"])


# Search's answers for the United States in 2023 as dev Search gave them: the CRS
# bilateral health part, its inclusive form, the DAC1 total counted gross, the two
# parts' wholes and a grants part with no sector choice, each a one-part
# envelope's part, by name.
US_2023: dict[str, dict[str, Any]] = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "agents" / "share_whole_us_2023.json").read_text()
)


def us_2023_block(name: str) -> dict[str, Any]:
    """The spec block of `US_2023`'s part `name`."""
    return US_2023[name]["spec"]


def dac1_with_contributions() -> dict[str, Any]:
    """`US_2023`'s DAC1 total counted gross with the provider choice dfo-apis gives a
    DAC1 total (`search.scope.provider._published_table` there): core contributions
    to multilaterals held, under the rule `contribution_total`; bilateral flows
    available as DAC1 bilateral ODA, an option binding the `dac1AidType` slot to aid
    type 1015 in place of a provider scope; and the inclusive scope unavailable with
    `contributions_counted`."""
    block = json.loads(json.dumps(us_2023_block("dac1_total_gross")))
    scope = block["resolved"]["scope_choices"]
    available = {"status": "available", "detail": {}}
    scope["choices"].append(
        {
            "id": f"{scope['id']}:flow_scope",
            "axis": "flow_scope",
            "rule": "contribution_total",
            "provenance": "default",
            "active": "flow_scope:contributions",
            "options": [
                {
                    "option_id": "flow_scope:bilateral",
                    "label": "bilateral flows only",
                    "binding": {
                        "kind": "slot",
                        "slot": "dac1AidType",
                        "state": "value",
                        "refs": ["DAC1AidType1015"],
                    },
                    "availability": available,
                },
                {
                    "option_id": "flow_scope:inclusive",
                    "label": "bilateral plus imputed multilateral",
                    "binding": {"kind": "provider", "scope": "inclusive"},
                    "availability": {
                        "status": "unavailable",
                        "code": "contributions_counted",
                        "detail": {"dataset": "provenance/OECDDAC1"},
                    },
                },
                {
                    "option_id": "flow_scope:contributions",
                    "label": "bilateral plus core contributions to multilaterals",
                    "binding": {"kind": "provider", "scope": "contributions"},
                    "availability": available,
                },
            ],
        }
    )
    return block


def dac1_multilateral() -> dict[str, Any]:
    """`dac1_with_contributions` read as DAC1 multilateral ODA, as dfo-apis gives
    that total: core contributions to multilaterals alone held, an option binding
    the `dac1AidType` slot to aid type 2000 in place of a provider scope."""
    block = dac1_with_contributions()
    choice = block["resolved"]["scope_choices"]["choices"][-1]
    choice["rule"] = "multilateral_total"
    choice["active"] = "flow_scope:multilateral"
    choice["options"].append(
        {
            "option_id": "flow_scope:multilateral",
            "label": "core contributions to multilaterals",
            "binding": {
                "kind": "slot",
                "slot": "dac1AidType",
                "state": "value",
                "refs": ["DAC1AidType2000"],
            },
            "availability": {"status": "available", "detail": {}},
        }
    )
    return block


def total_without_bilateral() -> dict[str, Any]:
    """`dac1_with_contributions` with its bilateral option unavailable
    (`provider_not_offered`): a published total counting core contributions to
    multilaterals that serves no other provider scope, so no input can be moved to
    it on bilateral flows."""
    block = dac1_with_contributions()
    choice = block["resolved"]["scope_choices"]["choices"][-1]
    bilateral = choice["options"][0]
    bilateral["binding"] = {"kind": "provider", "scope": "bilateral"}
    bilateral["availability"] = {
        "status": "unavailable",
        "code": "provider_not_offered",
        "detail": {"why": "dataset"},
    }
    return block


# The whole `WholeCompiles` answers over every donor or recipient of each health part.
_WHOLE_OF = {"health": "whole", "health_inclusive": "whole_inclusive"}


class WholeCompiles:
    """A tool surface whose `resolve_definition` answers a whole request on the US
    health part as Search derives it (`whole: {axis}`, on the axis posted): the part on
    bilateral flows has as its whole the same part on the inclusive scope, the CRS's
    declared provider whole, with `resolved.scope_choices.derived` stating the pair
    (`derived_answer`); the part on the inclusive scope already is its whole, and is
    refused `requested_option_unavailable`. A whole over every donor or recipient
    answers `US_2023`'s whole of the part on the provider option posted (`_WHOLE_OF`).
    With `refusal`, every whole request is
    refused so. A compile on a provider option (route 5's `{base, options}`) answers
    the route 4 part describing the health part on that option, with its stored
    definition in `definitions` (`compiled_answer`).
    A whole is answered under `WHOLE_ANSWER_META_KEY`, which `Route5Wholes` reads.
    Each call's arguments are recorded in `calls`. With `searched`, its `search`
    answers that part of `US_2023` (`searched_answer`), and is recorded in `calls` as
    well."""

    def __init__(
        self,
        *,
        refusal: Mapping[str, Any] | None = None,
        searched: str | None = None,
    ) -> None:
        self.calls: list[Mapping[str, Any]] = []
        self.definitions: dict[str, dict[str, Any]] = {}
        self.refusal = refusal
        self.searched = searched

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        self.calls.append(arguments)
        if self.searched is not None and op == "search":
            return searched_answer(US_2023[self.searched], self.definitions)
        assert op == "resolve_definition", op
        if "whole" not in arguments:
            # A compile of the health part on a provider option, as alignment posts it.
            (provider,) = [o for o in arguments["scope_options"] if option_axis(o) == "flow_scope"]
            name = {"flow_scope:bilateral": "health", "flow_scope:inclusive": "health_inclusive"}
            return compiled_answer(
                us_2023_block(name[provider]),
                self.definitions,
                options=arguments["scope_options"],
            )
        axis = arguments["whole"]["axis"]
        if self.refusal is not None:
            return ToolCallResult(is_error=True, structured_content=dict(self.refusal))
        # The provider option the posted dataset counts on; the health part takes
        # bilateral flows by default.
        provider = next(
            (o for o in arguments["options"] if option_axis(o) == "flow_scope"),
            "flow_scope:bilateral",
        )
        if axis != "flow_scope":
            # A donor or recipient whole: the part on the option posted, and its whole.
            name = {"flow_scope:bilateral": "health", "flow_scope:inclusive": "health_inclusive"}
            whole = derived_answer(
                us_2023_block(name[provider]),
                us_2023_block(_WHOLE_OF[name[provider]]),
                axis=axis,
            )
        elif provider != "flow_scope:bilateral":
            return ToolCallResult(is_error=True, structured_content=dict(PART_IS_WHOLE))
        else:
            whole = derived_answer(
                us_2023_block("health"), us_2023_block("health_inclusive"), axis=axis
            )
            # Search derives the whole from the posted dataset, on its default bilateral
            # flows.
            whole["resolved"]["scope_choices"]["derived"]["part"]["spec_id"] = arguments["spec_id"]
        part = {"status": "definite", "spec": whole}
        return ToolCallResult(is_error=False, meta={WHOLE_ANSWER_META_KEY: {"parts": [part]}})


# A whole request Search refuses because the part already is its whole, as data-mcp
# relays it.
PART_IS_WHOLE: Mapping[str, Any] = {
    "code": "upstream_error",
    "retry_mode": "do_not_retry",
    "message": "The whole of this part cannot be derived: part_is_whole.",
    "fix": {"detail": "The whole of this part cannot be derived: part_is_whole."},
    "upstream_code": "requested_option_unavailable",
}


def derived_answer(
    part: Mapping[str, Any],
    whole: Mapping[str, Any],
    *,
    axis: str = "flow_scope",
    kind: str | None = None,
) -> dict[str, Any]:
    """A copy of `whole`, the spec block of the whole of the spec block `part` on
    `axis`, whose scope states the pair as Search derives it
    (`resolved.scope_choices.derived`, of `kind`): each side's spec_id, its option on
    the axis and on the provider axis, and its parties. A side with no provider choice
    states no provider option. Unless `kind` says otherwise, it is Search's own: an
    option on the provider axis, and on a donor or recipient axis a sum over its
    members where `whole` leaves that side open, else a published total."""
    if kind is None:
        opened = open_side_column(block_open_axes(whole["resolved"]), axis)
        kind = (
            "option"
            if axis == "flow_scope"
            else "sum_of_members"
            if opened is not None
            else "published_total"
        )

    def side(block: Mapping[str, Any], option: str) -> dict[str, Any]:
        scope = (block["resolved"].get("scope_choices") or {}).get("choices") or ()
        provider = next((c["active"] for c in scope if c["axis"] == "flow_scope"), None)
        entities = block["definition"]["identity"].get("entities") or {}
        return {
            "spec_id": block["spec_id"],
            "option_id": provider if axis == "flow_scope" else f"{axis}:{option}",
            **({"provider": provider} if provider is not None else {}),
            "populations": {role: list(refs) for role, refs in entities.items()},
        }

    answered = json.loads(json.dumps(whole))
    answered["resolved"]["scope_choices"]["derived"] = {
        "axis": axis,
        "kind": kind,
        "part": side(part, "named"),
        "whole": side(whole, "whole"),
        "alternatives": [],
    }
    return answered


class Overlapping:
    """`surface` with each call held open for a moment, recording in `most` the
    most calls it had open at once, so a test can tell calls made together from
    calls made one after another."""

    def __init__(self, surface: Any) -> None:
        self.surface = surface
        self.open = 0
        self.most = 0

    async def list_tools(self) -> list[Any]:
        return await self.surface.list_tools()

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        self.open += 1
        self.most = max(self.most, self.open)
        try:
            # Long enough for every call started in the same step to open.
            await asyncio.sleep(0.01)
            return await self.surface.call_tool(op=op, arguments=arguments, on_progress=on_progress)
        finally:
            self.open -= 1
