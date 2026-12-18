"""Studio wire seeds: the dataset a Search result hands over and the operations the question asked of it.

A seed takes one of two forms. `Seed` is a `/v2` Search part's own `dataset` and
`steps`, copied verbatim, so a forecast's year arrives as its step's `period`.
`VersionOneSeed` is the form an older Search page wrote: a version 1 spec block and the
operations. `read_seed` reads either as a `HeldSeed`, the form the seeds slot keeps.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from common.apis.identity_view import engine_view, is_version_2
from data_mcp.definitions.writes import MAX_IDENTITY_BYTES, SPEC_ID_PATTERN
from pydantic import Field, field_validator, model_validator

from harness.wire.base import WireModel

# The operations one part carries, and the length of an operation's phrase.
# The Search API's request model takes at most eight operations on a part,
# each with a phrase of at most 200 characters, and echoes no more.
MAX_SEED_OPERATIONS = 8
MAX_OPERATION_PHRASE_CHARS = 200

# The largest Spec block a version one seed (`harness.wire.seed.VersionOneSeed`) may
# carry, in bytes of compact JSON. The dev Search API's blocks for CRS flows measure
# 300 to 420 KB, most of it the 200 stat_var items the block lists and its trace; a
# population block, 42 KB.
MAX_SEED_SPEC_BYTES = 1_048_576

# The longest `dataset.href` a `Seed` carries. The link is a `/v2` path such as
# `/v2/datasets/spec_<32 hex>/versions/<id>`, about 100 characters, and Search copies it
# unread into the seed; 2,048 characters is the usual ceiling for a URL.
MAX_SEED_HREF_CHARS = 2_048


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


class SeedDataset(WireModel):
    """A `/v2` Search part's `dataset` member: the dataset's id and its link."""

    id: str = Field(pattern=SPEC_ID_PATTERN)
    href: str | None = Field(default=None, max_length=MAX_SEED_HREF_CHARS)


class SeedStep(WireModel):
    """A `/v2` Search part's step: an operation on its data, as `SeedOperation` is,
    with the year a forecast projects to as `period`."""

    verb: OperationVerb
    phrase: str = Field(min_length=1, max_length=MAX_OPERATION_PHRASE_CHARS)
    over: OperationAxis | None = None
    period: int | None = Field(default=None, strict=True, ge=MIN_TARGET_YEAR, le=MAX_TARGET_YEAR)

    @model_validator(mode="after")
    def _a_period_is_a_forecast_s(self) -> SeedStep:
        """Search sets a step's `period` on a forecast alone."""
        if self.period is not None and self.verb is not OperationVerb.FORECAST:
            raise ValueError("period is set only on a forecast")
        return self

    def operation(self) -> SeedOperation:
        """This step as the operation the seeds slot holds."""
        return SeedOperation(
            verb=self.verb, phrase=self.phrase, over=self.over, target_year=self.period
        )


class Seed(WireModel):
    """A Search result handed to Studio: a definite `/v2` part's `dataset` and the
    `steps` Studio reads, each copied verbatim from the part.

    `harness.graph.seeds.resolve_seed` describes the dataset again by its id
    (route 4) and reads its stored definition (route 6), so every fact the turn
    reads of the dataset is dfo-apis' own. The steps are the one member dfo-apis
    cannot give from the id: they are the question's, and the seed's hand-back
    (`harness.graph.seeds.seeds_hand_back`) lists them beside the part.
    """

    dataset: SeedDataset
    steps: list[SeedStep] = Field(default_factory=list, max_length=MAX_SEED_OPERATIONS)


class VersionOneSeed(WireModel):
    """A Search result as an older Search page hands it over: the version 1 spec block
    of the part (`spec`), and the operations the question asked of it.

    The block's `spec_id` and the identity its definition states are what the harness
    reads of it: `harness.graph.seeds.resolve_seed` asks route 5 for the `/v2` dataset
    the identity imports to, as a stored conversation's conversion does
    (`harness.turn.conversation.store.convert`), then describes that dataset.
    """

    spec: dict[str, Any]
    operations: list[SeedOperation] = Field(default_factory=list, max_length=MAX_SEED_OPERATIONS)

    @field_validator("spec")
    @classmethod
    def _within_the_size_cap(cls, spec: dict[str, Any]) -> dict[str, Any]:
        """The block measures at most `MAX_SEED_SPEC_BYTES` of compact JSON."""
        size = len(json.dumps(spec, separators=(",", ":"), default=str).encode())
        if size > MAX_SEED_SPEC_BYTES:
            raise ValueError(
                f"the seed's spec block is {size:,} bytes, past the "
                f"{MAX_SEED_SPEC_BYTES:,}-byte cap on one seed"
            )
        return spec

    @field_validator("spec")
    @classmethod
    def _a_block_with_an_identity(cls, spec: dict[str, Any]) -> dict[str, Any]:
        """The block names a `spec_` id and states a version 1 identity under
        `definition.identity`: one with a `shape` and no `"identity_version": 2`."""
        spec_id = spec.get("spec_id")
        if not isinstance(spec_id, str) or re.fullmatch(SPEC_ID_PATTERN, spec_id) is None:
            raise ValueError("spec names no spec_ id")
        identity = block_identity(spec)
        if identity is None:
            raise ValueError("spec states no version 1 identity under definition.identity")
        size = len(json.dumps(identity, separators=(",", ":"), ensure_ascii=False).encode())
        if size > MAX_IDENTITY_BYTES:
            raise ValueError(
                f"the identity is {size:,} bytes, past the {MAX_IDENTITY_BYTES:,}-byte cap"
            )
        return spec


def block_identity(spec: Mapping[str, Any]) -> dict[str, Any] | None:
    """The version 1 identity the spec block `spec` states under `definition.identity`,
    one with a `shape` and no `"identity_version": 2`; `None` where it states none."""
    definition = spec.get("definition")
    identity = definition.get("identity") if isinstance(definition, Mapping) else None
    if (
        isinstance(identity, Mapping)
        and not is_version_2(identity)
        and isinstance(engine_view(identity).get("shape"), Mapping)
    ):
        return dict(identity)
    return None


class VersionOneReference(WireModel):
    """A version 1 seed's dataset as the seeds slot holds it: its id and identity."""

    spec_id: str = Field(pattern=SPEC_ID_PATTERN)
    identity: dict[str, Any]


class HeldSeed(WireModel):
    """A seed as the seeds slot holds it: the `/v2` dataset id of a `Seed`, or the
    version 1 id and identity of a `VersionOneSeed`, and the operations."""

    dataset_id: str | None = Field(default=None, pattern=SPEC_ID_PATTERN)
    version_1: VersionOneReference | None = None
    operations: list[SeedOperation] = Field(default_factory=list, max_length=MAX_SEED_OPERATIONS)

    @model_validator(mode="after")
    def _one_dataset(self) -> HeldSeed:
        if (self.dataset_id is None) == (self.version_1 is None):
            raise ValueError("a held seed names a dataset id or a version 1 dataset")
        return self

    def slot_form(self) -> dict[str, Any]:
        """This seed in the wire form `read_seed` reads it back from, holding only what
        the harness reads: a `Seed`'s dataset id and steps, or a `VersionOneSeed`'s
        block id and identity and its operations."""
        if self.version_1 is not None:
            return {
                "spec": {
                    "spec_id": self.version_1.spec_id,
                    "definition": {"identity": self.version_1.identity},
                },
                "operations": [
                    op.model_dump(mode="json", exclude_none=True) for op in self.operations
                ],
            }
        return {
            "dataset": {"id": self.dataset_id},
            "steps": [
                SeedStep(
                    verb=op.verb, phrase=op.phrase, over=op.over, period=op.target_year
                ).model_dump(mode="json", exclude_none=True)
                for op in self.operations
            ],
        }

    @property
    def named_id(self) -> str:
        """The id the seed was handed over under: its dataset id, or its version 1 id."""
        if self.dataset_id is not None:
            return self.dataset_id
        assert self.version_1 is not None
        return self.version_1.spec_id


def read_seed(item: object) -> HeldSeed:
    """`item`, one entry of `seed_spec`, read as a `VersionOneSeed` where it holds a
    `spec` block and as a `Seed` otherwise, and held as a `HeldSeed`.

    Raises:
        ValidationError: If `item` is neither form.
    """
    if isinstance(item, Mapping) and "spec" in item:
        old = VersionOneSeed.model_validate(item)
        identity = block_identity(old.spec)
        assert identity is not None
        return HeldSeed(
            version_1=VersionOneReference(spec_id=old.spec["spec_id"], identity=identity),
            operations=old.operations,
        )
    seed = Seed.model_validate(item)
    return HeldSeed(
        dataset_id=seed.dataset.id, operations=[step.operation() for step in seed.steps]
    )
