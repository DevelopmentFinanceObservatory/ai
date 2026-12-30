"""Turn-record builders: parts, manifests, served identities and the switchable scope.

A scoped part is a definite `/v2` part's reading facts, with its scope alternatives
(`scope_options`) on the sector, region and measure-basis axes of US health aid to
Africa, each option labelled for readers.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harness.cards.records.plan import PlanRecord
from harness.cards.records.text import SearchReading
from harness.plan.model.plan import Plan
from harness.plan.search.alternatives import part_alternatives
from harness.plan.search.scope_choices import ServedComponent, ServedRole, ServedScope

FIXTURE = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "cards" / "turn_records_recorded.json").read_text()
)


_SEARCHED_SPEC = "spec_6d04429386509f8f28af0a969ffa478b"


def named_plan(name: str) -> Plan:
    return Plan.model_validate(FIXTURE["plans"][name])


def top_donors_plan() -> tuple[Plan, PlanRecord]:
    plan = named_plan("guatemala_top_donors").approve(at=datetime.now(UTC))
    record = PlanRecord.from_plan(plan, searched={_SEARCHED_SPEC}, failed_steps={"top_donors"})
    return plan, record


_SCOPE: dict[str, Any] = json.loads(
    (
        Path(__file__).parents[4]
        / "data-mcp/tests/fixtures/definitions/scope_choices_us_health_africa.json"
    ).read_text()
)
# What settled each axis of `_SCOPE`, as a `/v2` part's active option states it.
_SETTLED_BY = {"explicit": "asked", "carried": "carried", "default": "assumed"}
# The identity the part's choices compile to.
_IDENTITY: dict[str, Any] = _SCOPE["base"]["identity"]


def scope_options(
    *, labels: Mapping[str, str], active: Mapping[str, str], settled: Mapping[str, str]
) -> dict[str, Any]:
    """`_SCOPE`'s choices as a `/v2` part's scope alternatives, as a stored reading
    keeps them: each option labelled as `labels` says, else as dfo-apis wrote it, the
    one `active` names on its axis active and settled as `settled` says, and an
    option that cannot serve unavailable, with its availability's reason and years."""
    alternatives = [
        {
            "relation": "scope",
            "axis": choice["axis"],
            "id": option["option_id"],
            "label": labels.get(option["option_id"], option["label"]),
            "active": option["option_id"] == active[choice["axis"]],
            "available": option["availability"]["status"] != "unavailable",
        }
        | (
            {"settled_by": settled[choice["axis"]]}
            if option["option_id"] == active[choice["axis"]]
            else {}
        )
        | ({"reason": code} if (code := option["availability"].get("code")) else {})
        | (
            {"years": option["availability"]["years"]}
            if option["availability"]["status"] == "partial"
            else {}
        )
        for choice in _SCOPE["choices"]
        for option in choice["options"]
    ]
    return part_alternatives({"alternatives": alternatives}).model_dump(
        mode="json", exclude_none=True
    )


_STATED_LABELS = {
    "sector:120": "health, CRS 120 alone",
    "region:members_only": "Africa's countries only",
    "measure_basis:gross": "gross disbursements",
}


def scoped_part() -> dict[str, Any]:
    """A definite part carrying the scope alternatives dfo-apis lists for it, as the
    question settled them: health as CRS 120 alone, in the user's words; Africa's
    countries only, carried; gross disbursements by default. Its active options carry
    readers' labels."""
    return {
        "variable": "health aid",
        "status": "definite",
        "spec_id": _SCOPE["compiled"]["spec_id"],
        "scope_options": scope_options(
            labels=_STATED_LABELS,
            active={choice["axis"]: choice["active"] for choice in _SCOPE["choices"]},
            settled={
                choice["axis"]: _SETTLED_BY[choice["provenance"]] for choice in _SCOPE["choices"]
            },
        ),
    }


# Reader labels, as dfo-apis writes them, for US health aid to Africa: health as
# CRS 120 and 130, Africa with its regional buckets, gross disbursements.
_EXAMPLE_LABELS = {
    "sector:120+130": "health (CRS 120) and population and reproductive health (CRS 130)",
    "sector:120": "health (CRS 120)",
    "region:members_and_residuals": "Africa incl. regional buckets",
    "region:members_only": "Africa's countries only",
    "measure_basis:gross": "gross disbursements, current USD",
    "measure_basis:net": "net disbursements",
    "measure_basis:grant_equivalent": "grant equivalents",
}


EXAMPLE_LINE = (
    "Counted as: health (CRS 120) and population and reproductive health (CRS 130) · "
    "Africa incl. regional buckets · gross disbursements, current USD."
)

_DEFAULTS = {
    "sector": "sector:120+130",
    "region": "region:members_and_residuals",
    "measure_basis": "measure_basis:gross",
}


def example_part(variable: str = "health aid", **active: str) -> dict[str, Any]:
    """`scoped_part` settled by declared defaults alone: health as CRS 120
    and 130, Africa with its regional buckets, gross disbursements, each
    option labelled as `_EXAMPLE_LABELS` says. `active` replaces an axis's
    active option."""
    return {
        **scoped_part(),
        "variable": variable,
        "spec_id": _SCOPE["base"]["spec_id"],
        "scope_options": scope_options(
            labels=_EXAMPLE_LABELS,
            active=_DEFAULTS | active,
            settled=dict.fromkeys(_DEFAULTS, "assumed"),
        ),
    }


def switchable_scope() -> dict[str, Any]:
    """The version 1 scope record Search's resolve route wrote for `scoped_part` (health
    as CRS 120 alone, the user's words; Africa's countries only, carried; gross
    disbursements by default, net out of reach beside CRS 120 alone), every option
    labelled as `_EXAMPLE_LABELS` says. It is the record a resolve-route spec block
    holds (`resolved.scope_choices`), which the stand-ins for dfo-apis describe as a
    `/v2` part."""
    scope = copy.deepcopy(_SCOPE)
    for choice in scope["choices"]:
        for option in choice["options"]:
            option["label"] = _EXAMPLE_LABELS[option["option_id"]]
    return scope


def switchable_options() -> dict[str, Any]:
    """`switchable_scope` as the scope alternatives a stored reading keeps: health as
    CRS 120 alone, asked; Africa's countries only, carried; gross disbursements,
    assumed, net out of reach beside CRS 120 alone."""
    return scope_options(
        labels=_EXAMPLE_LABELS,
        active={choice["axis"]: choice["active"] for choice in _SCOPE["choices"]},
        settled={choice["axis"]: _SETTLED_BY[choice["provenance"]] for choice in _SCOPE["choices"]},
    )


def served_manifest(identity: dict[str, Any], *, spec_id: str = "spec_served") -> dict[str, Any]:
    """A `get_data` manifest minted for `identity`, covering 2015 to 2024."""
    return {
        "definition": {"schema_version": 1, "spec_id": spec_id, "identity": identity},
        "coverage": {
            "rows": 30,
            "dimensions": [],
            "window": {"start_year": 2015, "end_year": 2024},
        },
    }


def served_identity(
    *,
    residuals: bool = True,
    places: list[str] | None = None,
    netting: str | None = "Gross",
    **shape: str,
):
    """The example part's identity as a fetch served it: with or without the
    regional bucket, narrowed to `places` when given, on `netting`, and
    `shape` over its measure."""
    identity = copy.deepcopy(_IDENTITY)
    if not residuals:
        identity["entities"]["destination"] = ["country/GHA", "country/KEN"]
    if places is not None:
        identity["entities"]["destination"] = places
    identity["slots"] = [s for s in identity["slots"] if s["property"] != "nettingBasis"]
    if netting is not None:
        identity["slots"].append(
            {"property": "nettingBasis", "binding": {"state": "value", "ref": netting}}
        )
    identity["shape"] |= shape
    return identity


def fetched_part(part: dict[str, Any], identity: dict[str, Any] | None = None) -> dict[str, Any]:
    """`part`'s reading after a fetch returned data, served as `identity` when given."""
    reading = SearchReading.from_part(part).with_fetch({"summary": "30 observations"})
    if identity is not None and reading.scope_options is not None:
        assert reading.fetch is not None
        served = stored_served(served_manifest(identity))
        reading = reading.model_copy(
            update={"fetch": reading.fetch.model_copy(update={"served": served})}
        )
    return reading.model_dump(mode="json")


def stored_served(manifest: Mapping[str, Any]) -> ServedScope:
    """The `ServedScope` a stored search reading's fetch holds for the v1 mint `manifest`
    it retrieved: the refs bound on each role of the minted identity, the shape's
    measured property, the `nettingBasis` slot's bound value, and the trace's components,
    else one `whole` component over the covered window. A `/v2` version states none of
    these, so only a record stored from a v1 retrieval holds one."""
    identity = manifest["definition"]["identity"]
    roles = [
        ServedRole(role=role, members=len(refs))
        for role, refs in (identity.get("entities") or {}).items()
    ]
    netting = next(
        (
            binding.get("ref")
            for slot in identity.get("slots") or ()
            if slot.get("property") == "nettingBasis"
            and (binding := slot.get("binding") or {}).get("state") in ("value", "exact")
        ),
        None,
    )
    window = (manifest.get("coverage") or {}).get("window") or {}
    listed = (manifest.get("trace") or {}).get("components") or ()
    components = (
        tuple(
            ServedComponent(
                role=component["role"],
                periods=tuple(tuple(span) for span in component.get("periods") or ()) or None,
            )
            for component in listed
        )
        if listed
        else (ServedComponent(role="whole", periods=((window["start_year"], window["end_year"]),)),)
    )
    return ServedScope(
        spec_id=manifest["definition"]["spec_id"],
        roles=tuple(roles),
        measured_property=(identity.get("shape") or {}).get("measured_property"),
        netting_basis=netting,
        components=components,
    )
