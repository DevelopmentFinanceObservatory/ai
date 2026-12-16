"""Turn-record builders: parts, manifests, served identities and the switchable scope."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common.apis.composite import manifest_components
from harness.cards.records.plan import PlanRecord
from harness.cards.records.text import SearchReading
from harness.plan.model.plan import Plan
from harness.plan.search.scope_choices import (
    EntitiesBinding,
    PartScope,
    ServedComponent,
    ServedRole,
    ServedScope,
)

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


def scoped_part() -> dict[str, Any]:
    """A definite part carrying the scope choices dfo-apis wrote for it, its
    active options given readers' labels."""
    scope = json.loads(
        (
            Path(__file__).parents[4]
            / "data-mcp/tests/fixtures/definitions/scope_choices_us_health_africa.json"
        ).read_text()
    )
    labels = {
        "sector:120": "health, CRS 120 alone",
        "region:members_only": "Africa's countries only",
        "measure_basis:gross": "gross disbursements",
    }
    for choice in scope["choices"]:
        for option in choice["options"]:
            option["label"] = labels.get(option["option_id"], option["label"])
    return {
        "variable": "health aid",
        "status": "definite",
        "spec_id": scope["compiled"]["spec_id"],
        "scope": scope,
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


def example_part(variable: str = "health aid", **active: str) -> dict[str, Any]:
    """`_scoped_part` settled by declared defaults alone: health as CRS 120
    and 130, Africa with its regional buckets, gross disbursements, each
    option labelled as `_EXAMPLE_LABELS` says. `active` replaces an axis's
    active option."""
    part = scoped_part()
    scope = part["scope"]
    defaults = {
        "sector": "sector:120+130",
        "region": "region:members_and_residuals",
        "measure_basis": "measure_basis:gross",
    }
    for choice in scope["choices"]:
        choice["provenance"] = "default"
        choice["active"] = active.get(choice["axis"], defaults[choice["axis"]])
        for option in choice["options"]:
            option["label"] = _EXAMPLE_LABELS[option["option_id"]]
    scope["entries"] = []
    return {**part, "variable": variable, "spec_id": scope["base"]["spec_id"]}


def switchable_scope() -> dict[str, Any]:
    """The scope choices of `_scoped_part` (health as CRS 120 alone, the
    user's words; Africa's countries only, carried; gross disbursements by
    default, net out of reach beside CRS 120 alone), every option labelled as
    `_EXAMPLE_LABELS` says."""
    scope = scoped_part()["scope"]
    for choice in scope["choices"]:
        for option in choice["options"]:
            option["label"] = _EXAMPLE_LABELS[option["option_id"]]
    return scope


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
    identity = copy.deepcopy(example_part()["scope"]["base"]["identity"])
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
    if identity is not None and (reading.scope is not None or reading.scope_options is not None):
        assert reading.fetch is not None
        served = stored_served(served_manifest(identity), scope=reading.scope)
        reading = reading.model_copy(
            update={"fetch": reading.fetch.model_copy(update={"served": served})}
        )
    return reading.model_dump(mode="json")


def stored_served(manifest: Mapping[str, Any], *, scope: PartScope | None) -> ServedScope:
    """The `ServedScope` a stored search reading's fetch holds for the v1 mint `manifest`
    it retrieved, compacted against the part's `scope`: the refs bound on each role of
    the minted identity, a residual where a scope option adds it beside the members and
    narrowed where it leaves out a member the compiled identity binds, the shape's
    measured property, the `nettingBasis` slot's bound value, and the trace's components,
    else one `whole` component over the covered window. A `/v2` version states none of
    these, so only a record stored from a v1 retrieval holds one."""
    identity = manifest["definition"]["identity"]
    residual_refs = {
        ref
        for choice in (scope.choices if scope is not None else ())
        for option in choice.options
        if isinstance(option.binding, EntitiesBinding)
        for ref in option.binding.add
    }
    compiled = (scope.compiled.identity.get("entities") if scope is not None else None) or {}
    roles = []
    for role, refs in (identity.get("entities") or {}).items():
        residuals = tuple(ref for ref in refs if ref in residual_refs)
        members = {ref for ref in compiled.get(role) or () if ref not in residual_refs}
        roles.append(
            ServedRole(
                role=role,
                members=len(refs) - len(residuals),
                residuals=residuals,
                narrowed=not members <= set(refs),
            )
        )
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
    listed = manifest_components(manifest.get("trace") or {})
    components = (
        tuple(
            ServedComponent(role=component.role, periods=tuple(component.periods) or None)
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
