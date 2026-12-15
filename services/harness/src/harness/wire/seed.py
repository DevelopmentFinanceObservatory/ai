"""Studio wire seeds: the dataset a Search result hands over and the operations the question asked of it."""

from __future__ import annotations

from enum import StrEnum

from data_mcp.definitions.writes import SPEC_ID_PATTERN
from pydantic import Field, model_validator

from harness.wire.base import WireModel

# The operations one part carries, and the length of an operation's phrase.
# The Search API's request model takes at most eight operations on a part,
# each with a phrase of at most 200 characters, and echoes no more.
MAX_SEED_OPERATIONS = 8
MAX_OPERATION_PHRASE_CHARS = 200


class OperationVerb(StrEnum):
    """The analysis a Search question asked for that Search itself does not do."""

    RANK = "rank"
    AGGREGATE = "aggregate"
    GROWTH = "growth"
    SHARE_OF = "share_of"
    EXPLAIN = "explain"
    FORECAST = "forecast"
    REPORT = "report"


class OperationAxis(StrEnum):
    """The dimension an operation runs over."""

    PLACE = "place"
    ORIGIN = "origin"
    DESTINATION = "destination"
    CATEGORY = "category"
    YEAR = "year"


# The bounds the Search API sets on a forecast's `target_year`.
MIN_TARGET_YEAR = 1000
MAX_TARGET_YEAR = 2200


class SeedOperation(WireModel):
    """An operation on a seed's data, the Search API's `Operation`: `phrase`
    is the question's own words for it, `over` its axis when it has one, and
    `target_year` the year a forecast projects to when the question names one."""

    verb: OperationVerb
    phrase: str = Field(min_length=1, max_length=MAX_OPERATION_PHRASE_CHARS)
    over: OperationAxis | None = None
    target_year: int | None = Field(
        default=None, strict=True, ge=MIN_TARGET_YEAR, le=MAX_TARGET_YEAR
    )

    @model_validator(mode="after")
    def _a_target_year_is_a_forecast_s(self) -> SeedOperation:
        """Search sets `target_year` on a forecast alone, and refuses it on any other verb."""
        if self.target_year is not None and self.verb is not OperationVerb.FORECAST:
            raise ValueError("target_year is set only on a forecast")
        return self


class Seed(WireModel):
    """A Search result handed to Studio: the id of the dataset the user saw, and the
    operations the question asked of it.

    `harness.graph.seeds.resolve_seed` describes the dataset again by `dataset_id`
    (route 4) and reads its stored definition (route 6), so every fact the turn
    reads of the dataset is dfo-apis' own. The operations are the one member
    dfo-apis cannot give from the id: they are the question's, and the seed's
    hand-back (`harness.graph.seeds.seeds_hand_back`) lists them beside the part.
    """

    dataset_id: str = Field(pattern=SPEC_ID_PATTERN)
    operations: list[SeedOperation] = Field(default_factory=list, max_length=MAX_SEED_OPERATIONS)
