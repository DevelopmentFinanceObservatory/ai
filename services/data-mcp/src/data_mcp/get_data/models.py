"""The get_data tool's request models, `GetDataScope` and `Breakdown`."""

from __future__ import annotations

import re
from typing import Any, Literal

from common.apis.dcid import ENTITY_DCID_MARKER
from pydantic import BaseModel, ConfigDict, Field, model_validator

# The mixer behind a mint request supports at most 3 entity-role slots per
# observation (`SdmxRoleCeilingError`, apis' `datasets_api/doors/mint.py`
# around lines 464-474); a role count beyond that already reaches a clean
# `request_invalid` refusal from the mint call itself. 8 stays as this
# tool's own bound rather than matching upstream's 3 exactly -- it exists to
# keep one call's resolve fan-out and mint request bounded against a
# pathological role count, not to preempt upstream's own refusal.
_MAX_ROLES = 8

# Same reasoning as `_MAX_ROLES`, applied to names summed across every role
# supplied in one call.
_MAX_ENTITY_NAMES = 50

# Matches the resolve door's own per-text limit
# (`data_mcp.upstream.resolution._MAX_NAME_CHARS`): a name longer than this could
# never resolve, so rejecting it locally saves a wasted round trip.
_MAX_ENTITY_NAME_CHARS = 200

# An unmarked value other tools' output shows as a dcid (`country/KEN` in a digest, a
# recall entry or the canvas digest). Namespaced graph dcids are `prefix/segment[/...]`
# (`country/KEN`, `geoId/13`, `wikidataId/Q30`), each segment `[A-Za-z0-9_.-]+` as
# apis' `graph_api.routing` defines the node door's `{dcid}` path, and every
# entity-role namespace is lowercase-initial. A slash alone is not enough:
# `Congo/Brazzaville` and `Bosnia/Herzegovina` are spoken names a caller types, so a
# capitalised segment before the slash is a name to resolve. A bare dcid such as
# `GroupOfSeven` has no slash and passes only behind `ENTITY_DCID_MARKER`. This decides what
# `get_data` treats as a dcid rather than a name to resolve; `common.apis.dcid.DCID_PATTERN`
# decides what the nodes route accepts.
_DCID_PATTERN = re.compile(r"^[a-z][A-Za-z0-9_.\-]*(?:/[A-Za-z0-9_.\-]+)+$")

# How `get_data` reads a spec that covers several StatVars: one series each, or their sum.
StatVarsReading = Literal["sum", "separate"]


class GetDataScope(BaseModel):
    """The scope override to apply before minting, mirroring the mint route's own `scope` block.

    Each supplied top-level member -- `entities`, `window`, `facets` --
    REPLACES that whole member on the stored definition; an omitted member
    leaves the corresponding part of the definition untouched. See
    `get_data`'s own docstring for the replace-whole rule and its worked
    example.
    """

    model_config = ConfigDict(extra="forbid")

    entities: dict[str, list[str]] | None = Field(
        default=None,
        description=(
            "role -> entity names, as spoken, e.g. "
            '{"recipient": ["Togo", "Ghana"]}. A dcid marked dcid: (e.g. '
            '"dcid:country/GEO") is also accepted and skips resolution -- only '
            "to answer an entity_ambiguous refusal's candidate list from a "
            "prior call, never invented. Replaces the whole entities member -- an "
            "addition must restate every role you want kept. Omit to leave "
            "entities untouched; pass {} to clear them."
        ),
    )
    window: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Replaces the whole window member, e.g. "
            '{"kind": "range", "start_year": 2015, "end_year": 2024}. '
            'Add "include": ["partial"] or ["projected"] to serve the partly '
            "reported or projected years a read holds back: partial for years the "
            "user named, projected for a question about what comes next. "
            "Omit to leave the window untouched."
        ),
    )
    facets: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Replaces the whole facets member, keyed by axis -- one of "
            '"provenance", "measurementMethod", "unit". Each value is '
            'exactly {"ref": "..."}, e.g. {"provenance": {"ref": '
            '"OECD_DAC2A"}}. Omit to leave facets untouched.'
        ),
    )

    @model_validator(mode="after")
    def _entity_caps(self) -> GetDataScope:
        if self.entities is None:
            return self
        if len(self.entities) > _MAX_ROLES:
            raise ValueError(f"at most {_MAX_ROLES} roles, got {len(self.entities)}")
        total_names = sum(len(names) for names in self.entities.values())
        if total_names > _MAX_ENTITY_NAMES:
            raise ValueError(
                f"at most {_MAX_ENTITY_NAMES} entity names summed across roles, got {total_names}"
            )
        for names in self.entities.values():
            for name in names:
                if not 1 <= len(name) <= _MAX_ENTITY_NAME_CHARS:
                    raise ValueError(
                        f"entity name length must be 1..{_MAX_ENTITY_NAME_CHARS} characters, "
                        f"got {len(name)} for {name!r}"
                    )
                if entity_dcid(name) == "":
                    raise ValueError(
                        f"{name!r} carries the {ENTITY_DCID_MARKER} marker but no dcid"
                    )
        return self


def entity_dcid(value: str) -> str | None:
    """The dcid a `scope.entities` value names, or `None` for a name to resolve.

    A value behind the `dcid:` marker is the dcid after it: the marker is how an
    `entity_ambiguous` refusal names its candidates, and no spoken name starts with it, so a
    bare dcid such as `GroupOfSeven` passes too. An unmarked value is a dcid when it matches
    `_DCID_PATTERN`, as the dcids other tools' output shows do.
    """
    stripped = value.strip()
    if stripped.startswith(ENTITY_DCID_MARKER):
        return stripped.removeprefix(ENTITY_DCID_MARKER).strip()
    return stripped if _DCID_PATTERN.fullmatch(stripped) else None


class Breakdown(BaseModel):
    """One hierarchical code axis to keep, rolled up to one level of its hierarchy."""

    model_config = ConfigDict(extra="forbid")

    code_system: str = Field(
        min_length=1,
        description=(
            'The code system to break the total down by, e.g. "crsPurpose" for CRS sectors.'
        ),
    )
    level: int = Field(
        ge=0,
        description=(
            "The hierarchy depth to roll every code up to: 0 is the top level (for "
            "crsPurpose, the ten OECD sector groups), 1 the level below it, and so on."
        ),
    )

    def groupby(self) -> dict[str, Any]:
        """The `options.groupby` apis sums this breakdown with: keep the year and the
        code axis, roll each code up to its ancestor at `level`, and sum away every other
        summable code axis and `stat_var`. `by` is sorted, as apis records it."""
        return {
            "by": sorted(["time_period", self.code_system]),
            "op": "sum",
            "levels": {self.code_system: self.level},
        }
