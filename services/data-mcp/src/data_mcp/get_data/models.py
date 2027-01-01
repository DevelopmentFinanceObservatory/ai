from __future__ import annotations

import re
from typing import Any, Literal

from common.apis.dcid import ENTITY_DCID_MARKER
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Bounds one call's resolve fan-out and edit. A dataset has three roles at most.
_MAX_ROLES = 8

# Across every role in one call.
_MAX_ENTITY_NAMES = 50

# Must match the resolve route's per-text limit (`data_mcp.upstream.resolution._MAX_NAME_CHARS`): a
# longer name could never resolve.
_MAX_ENTITY_NAME_CHARS = 200

# An unmarked value other tools' output shows as a dcid, such as `country/KEN` or `geoId/13`. A
# slash alone is not enough: `Congo/Brazzaville` is a spoken name a caller types, so a capitalised
# segment before the slash is a name to resolve. A bare dcid such as `GroupOfSeven` passes only
# behind `ENTITY_DCID_MARKER`. `common.apis.dcid.DCID_PATTERN` is another rule: what the nodes route
# accepts.
_DCID_PATTERN = re.compile(r"^[a-z][A-Za-z0-9_.\-]*(?:/[A-Za-z0-9_.\-]+)+$")

StatVarsReading = Literal["sum", "separate"]


class GetDataScope(BaseModel):
    """The change of who and when to make before reading.

    Each supplied top-level member -- `entities`, `window`, `facets` --
    REPLACES that whole member of the dataset; an omitted member
    leaves the corresponding part of it untouched. See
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
            '"provenance/OECDCreditorReportingSystem"}}. Omit to leave facets untouched.'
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
    """The dcid a `scope.entities` value names, or `None` for a name to resolve. An
    `entity_ambiguous` refusal names its candidates behind the `dcid:` marker, and no spoken name
    starts with it.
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
