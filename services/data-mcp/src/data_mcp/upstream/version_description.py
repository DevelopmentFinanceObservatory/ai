"""The description apis serves for one v1 dataset version
(`GET /api/datasets/{id}/{content_version}/description`), as the mint digest
(`data_mcp.get_data.digest`) reads it: its title and `about` block name the data in the
lead, and its citation and caveats follow the series. The body follows dfo-spec-kit's
`description.schema.json`; `VersionDescription` keeps only the members the digest reads.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

_UNSEEN_FIELDS_ARE_DROPPED = ConfigDict(extra="ignore")


class DescribedSentence(BaseModel):
    """A caveat as served: the composer's sentence for it."""

    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    text: str


class DescribedCitation(BaseModel):
    """The composer's citation line, "<sources> via ONE DFO, retrieved <date>"."""

    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    text: str


class DescribedSource(BaseModel):
    """A source the description names: its provenance or input ref, `None` for an input
    whose id is unknown, and its label, the name the citation line gives it."""

    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    ref: str | None = None
    label: str


class DescribedRef(BaseModel):
    """A ref the description names, with its label."""

    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    ref: str
    label: str | None = None


class DescribedMeasure(BaseModel):
    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    label: str | None = None


class DescribedFixed(BaseModel):
    """A property every row holds one value of, such as the recipient Kenya."""

    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    property: DescribedRef
    value: DescribedRef


class DescribedPartyKinds(BaseModel):
    """How many of a flow role's values are parties, group totals and residuals (they sum
    to the role's count), and one group total, present when there is any."""

    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    party: int
    total: int
    residual: int
    example_total: DescribedRef | None = None


class DescribedVaries(BaseModel):
    """A property whose values differ across the data, and how many it holds: `None` for
    a role whose values are unknown. A flow role whose values are known and complete
    states its `party_kinds`."""

    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    property: DescribedRef
    count: int | None = None
    party_kinds: DescribedPartyKinds | None = None


def party_kinds(description: VersionDescription, role: str) -> DescribedPartyKinds | None:
    """The party-kind counts `description` states for the role column `role`, `None`
    when it states none, as for a role whose values are unknown or partial, or a
    description dfo-apis served before it stated them."""
    entry = next((e for e in description.about.varies if e.property.ref == role), None)
    return None if entry is None else entry.party_kinds


class DescribedUnit(BaseModel):
    """The data's unit and its label. `ref` is `None` for a unit named by currency
    alone and for a composed unit, whose sides the digest does not read."""

    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    ref: str | None = None
    label: str | None = None


class DescribedAbout(BaseModel):
    """What the data measures, what every row holds alike, what varies, and its unit."""

    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    measure: DescribedMeasure | None = None
    fixed: list[DescribedFixed] = []
    varies: list[DescribedVaries] = []
    unit: DescribedUnit | None = None


class VersionDescription(BaseModel):
    """The members of a served description `get_data` reads.

    `sources` names each source by the label its citation line uses. `gaps` lists the dotted paths of the members apis could not fill, `title` among
    them when today's words could not compose it. `about` is empty on a description
    served without one. Members the digest does not read, such as `freshness`,
    `steps` and a composed unit's sides, are left unparsed, so a change to their
    shape cannot fail the read.
    """

    model_config = _UNSEEN_FIELDS_ARE_DROPPED
    title: str
    caveats: list[DescribedSentence]
    cite: DescribedCitation
    gaps: list[str]
    about: DescribedAbout = DescribedAbout()
    sources: list[DescribedSource] = []
