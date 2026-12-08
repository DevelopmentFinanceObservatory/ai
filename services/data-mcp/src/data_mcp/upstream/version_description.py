"""The description apis serves for one dataset version, read for the `get_data` digest.

apis composes a version's description (`GET /api/datasets/{id}/{content_version}/description`)
from the record it stores at mint, and the cards the presentation
service draws carry the same description. `get_data` reads it once after each mint,
so the digest's citation and caveats are the words the card shows, its lead names
the data by the description's title and `about` block, and a summed frame's family is
named by its title. The body follows dfo-spec-kit's
`description.schema.json`; `VersionDescription` keeps only the members `get_data` reads.

`fetch_version_description` is the public entry point. Any failure, a refusal (404 for a
version without a record, 410 for a revoked one), a 503, a timeout or a body that
does not parse, logs one warning and returns `None`, and the digest renders without
a description, as it does without statistics.
"""

from __future__ import annotations

import logging

from common.service.call_limit import CallDeadline
from pydantic import BaseModel, ConfigDict, ValidationError

from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.holder import get_client

logger = logging.getLogger(__name__)

DESCRIPTION_ROUTE = "/api/datasets/{id}/{content_version}/description"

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


async def fetch_version_description(
    *, spec_id: str, content_version: str, deadline: CallDeadline
) -> VersionDescription | None:
    """The description of apis' version `{spec_id, content_version}`, or `None`.

    The pair is the manifest's own, which names apis' version. A frame minted
    with `options.columns` or `options.groupby` is held under a frame reference of
    its own, which apis serves no description for. The request carries no
    `If-None-Match`, so apis answers 200 or a refusal, never 304.
    """
    path = f"/api/datasets/{spec_id}/{content_version}/description"
    try:
        response = await get_client().request(
            "GET", path, route=DESCRIPTION_ROUTE, deadline=deadline
        )
        return VersionDescription.model_validate_json(response.content)
    except UpstreamError as exc:
        reason = (
            f"status={exc.status} code={exc.code}"
            if exc.status is not None
            else f"no response ({exc.detail})"
        )
        logger.warning("get_data: no description for %s/%s: %s", spec_id, content_version, reason)
    except ValidationError as exc:
        logger.warning(
            "get_data: the description of %s/%s did not parse: %s",
            spec_id,
            content_version,
            exc,
        )
    return None
