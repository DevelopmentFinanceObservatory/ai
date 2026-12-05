"""Parameter types the two-sided verbs (compare, sum_of, join) and ratio verbs (share_of, quotient_of) share."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from analysis_mcp.opspec.models import PinnedUnit
from analysis_mcp.opspec.types import FrameRefArgument

LeftFrameRef = Annotated[
    FrameRefArgument,
    Field(
        description=(
            "The left side's {spec_id, content_version} pair, naming a materialised "
            "frame or a prior verb result. Obtained from get_data's or a prior verb's "
            "own digest -- never invented. "
            "A bare spec_id also works: the server fetches the data itself."
        )
    ),
]
NumeratorFrameRef = Annotated[
    FrameRefArgument,
    Field(
        description=(
            "The numerator's {spec_id, content_version} pair, naming a materialised "
            "frame or a prior verb result. Obtained from get_data's or a prior verb's "
            "own digest -- never invented. "
            "A bare spec_id also works: the server fetches the data itself."
        )
    ),
]

LeftEntity = Annotated[
    dict[str, str] | None,
    Field(
        default=None,
        description=(
            "{role_column: value} narrowing the left side's rows: to one entity's own "
            "time series, or with on to the members to pair. Empty when frame_ref "
            "needs no narrowing. Role columns only -- stat_var and time_period are not "
            "accepted selectors."
        ),
    ),
]
RightEntity = Annotated[
    dict[str, str] | None,
    Field(default=None, description="Same as left_entity, for the right side."),
]
DenominatorEntity = Annotated[
    dict[str, str] | None,
    Field(default=None, description="Same as numerator_entity, for the denominator side."),
]

LeftUnit = Annotated[
    PinnedUnit | None,
    Field(
        default=None,
        description=(
            "Pins the left side's unit: one of a unit_heterogeneous refusal's fix.units values, a "
            "unit ref, a converted unit's {currency, prices, base_year, deflation_basis} object, or a composed "
            "unit's {numerator, denominator} object."
        ),
    ),
]
RightUnit = Annotated[
    PinnedUnit | None,
    Field(
        default=None,
        description=(
            "Pins the right side's unit: one of a unit_heterogeneous refusal's fix.units values, a "
            "unit ref, a converted unit's {currency, prices, base_year, deflation_basis} object, or a composed "
            "unit's {numerator, denominator} object."
        ),
    ),
]
NumeratorUnit = Annotated[
    PinnedUnit | None,
    Field(
        default=None,
        description=(
            "Pins the numerator's unit: one of a unit_heterogeneous refusal's fix.units values, a "
            "unit ref, a converted unit's {currency, prices, base_year, deflation_basis} object, or a composed "
            "unit's {numerator, denominator} object."
        ),
    ),
]
DenominatorUnit = Annotated[
    PinnedUnit | None,
    Field(
        default=None,
        description=(
            "Pins the denominator's unit: one of a unit_heterogeneous refusal's fix.units values, a "
            "unit ref, a converted unit's {currency, prices, base_year, deflation_basis} object, or a composed "
            "unit's {numerator, denominator} object."
        ),
    ),
]

PairOn = Annotated[
    dict[str, str] | list[str] | None,
    Field(
        default=None,
        description=(
            "Pairs the sides member by member: maps each left-side column to the "
            "right-side column holding the same entities, as "
            '{"destination": "observationAbout"}, or lists columns both sides '
            "name alike. Omit for one series a side."
        ),
    ),
]
