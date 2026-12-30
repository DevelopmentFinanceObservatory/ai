"""The dataset metadata `get_data`'s digest and series statistics are written from.

The version path (`data_mcp.get_data.version_path`) projects `/v2` facts into these models.
"""

from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidatorFunctionWrapHandler,
    field_validator,
)

# Applied to every model in this tree instead of the house `extra="forbid"`
# (see `search/tool.py`). `forbid` would mean any new field apis adds to
# the manifest (`series_count`, for instance) breaks every retrieval until
# this module catches up. `allow` would
# forward a field this service has never reviewed straight to the model,
# defeating the point of owning this shape at all. `ignore` does neither:
# an unrecognised field is silently dropped rather than surfaced, so
# retrieval keeps working across an upstream schema change and nothing
# unreviewed ever reaches the model.
_UNSEEN_FIELDS_ARE_DROPPED = ConfigDict(extra="ignore")


class RoleNoun(BaseModel):
    """What apis calls the members of a role, for the frame's kind of
    flow: a provider and providers of aid, a creditor and creditors of debt."""

    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    singular: str = Field(min_length=1)
    plural: str = Field(min_length=1)


class CoverageDimension(BaseModel):
    """One counted dimension of a mint: a declared role column, or `years`.

    `axis` is the flow axis (`origin`, `destination`) the role column's
    declared property sits on. It is absent for `years`, for a role no flow
    axis covers (`observationAbout`), and from an apis service that predates the
    field. A plain string, so an axis this service has not seen still
    parses.

    `noun` is what apis calls the role's members
    (`common.reading.period_note` counts them by it). It is absent for `years`, for a
    role apis words no noun for, and from an apis service that predates the
    field; a noun of any other shape reads as absent, so it fails no
    retrieval.
    """

    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    label: str
    count: int
    axis: str | None = None
    noun: RoleNoun | None = None

    @field_validator("noun", mode="wrap")
    @classmethod
    def _noun_or_absent(cls, noun: object, handler: ValidatorFunctionWrapHandler) -> object:
        try:
            return handler(noun)
        except ValidationError:
            return None


class CoverageModel(BaseModel):
    """What a frame holds: its rows and counted dimensions."""

    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    rows: int
    dimensions: list[CoverageDimension]


class CitationSource(BaseModel):
    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    ref: str
    label: str
    processing_level: str | None = None
    license: str | None = None


class CitationModel(BaseModel):
    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    text: str
    sources: list[CitationSource]


class WarningModel(BaseModel):
    """One warning a version states."""

    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    code: str
    severity: str
    message: str


class StatPointModel(BaseModel):
    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    value: float
    period: str


class SeriesChangeModel(BaseModel):
    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    absolute: float
    # Upstream's own field has no default, but every mint door serialises
    # the manifest with `exclude_none=True` (`doors/mint.py`), so a `None`
    # `percent` is absent from the wire rather than sent as `null`.
    percent: float | None = None


class SeriesEntityModel(BaseModel):
    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    role: str
    ref: str


# A series' facet, as `SeriesStatisticsModel.facet` carries it.
Facet = dict[str, str | dict[str, object]]


class SeriesStatisticsModel(BaseModel):
    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    stat_var: str
    entities: list[SeriesEntityModel]
    facet: Facet
    observations: int
    first: StatPointModel
    latest: StatPointModel
    minimum: StatPointModel
    maximum: StatPointModel
    # Same `exclude_none=True` reasoning as `SeriesChangeModel.percent`
    # above: a series with only one observation ships no `change` key at
    # all rather than `"change": null`.
    change: SeriesChangeModel | None = None
