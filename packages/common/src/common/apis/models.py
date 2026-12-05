from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal

# The one code this module mints itself, for a 2xx answer outside the contract.
RESPONSE_INVALID = "response_invalid"


class LiveApisNotConfigured(RuntimeError):  # noqa: N818 -- a configuration state, not a failed call
    """A principal this call needs is unset or blank. No request was made."""


class LiveApisError(Exception):
    """An apis service call failed.

    `status` is the HTTP status and `code` the problem body's machine-readable
    code, `None` when the body is not a problem document. `constraint_id` names the
    cause of a 409. `detail` is apis' own text.
    """

    def __init__(
        self,
        *,
        status: int | None,
        code: str | None,
        retryable: bool,
        constraint_id: str | None = None,
        detail: str | None = None,
    ) -> None:
        self.status = status
        self.code = code
        self.retryable = retryable
        self.constraint_id = constraint_id
        self.detail = detail
        super().__init__(f"dfo-apis call failed: status={status} code={code}")


class LiveApisTransportError(LiveApisError):
    """No response arrived, from a connection failure or a timeout."""

    def __init__(self, *, detail: str) -> None:
        super().__init__(status=None, code=None, retryable=True, detail=detail)


class LiveApisUnreadableAnswerError(LiveApisError):
    """An answer arrived that cannot be read: a body that does not decode, or redirects
    that loop. Its code is `response_invalid` and no retry mends it. httpx raises these
    with no status, so `status` is `None`: tell one from a transport failure by its type
    (`LiveApisTransportError`), not by its status."""

    def __init__(self, *, detail: str) -> None:
        super().__init__(status=None, code=RESPONSE_INVALID, retryable=False, detail=detail)


@dataclass(frozen=True)
class FramePair:
    """A stored frame, named by a dataset (`spec_`) or derived (`ops_`) id and its version."""

    spec_id: str
    content_version: str

    def as_json(self) -> dict[str, str]:
        return {"spec_id": self.spec_id, "content_version": self.content_version}


# How a stored version was rendered: `plain` for a raw version, `groupby` for a
# collapse whose `groupby` apis recorded, `without_party_totals` for a frame cut of
# the group totals of its open party roles and not summed, `not_recorded` for a derived
# version whose options apis recorded none of.
VersionRendering = Literal["plain", "groupby", "without_party_totals", "not_recorded"]


@dataclass(frozen=True)
class DatasetVersion:
    """One stored version of a dataset. `base_content_version` names the raw
    version a derived version (a groupby collapse, a party-totals cut, or both) was
    built from, else `None`. `groupby` is the mint request's `options.groupby` that
    made the collapse, set exactly when `rendering` is `groupby`.
    `without_party_totals` is true when the version's frame leaves out the group totals
    of its open party roles: on every `without_party_totals` rendering, and on a
    `groupby` one that summed such a frame.

    `enrichment_stamp` is the stamp a file of this version holding party-kind cells
    carries: the answering code index's digest when the version's frame holds a party
    role, and `None` when it holds none, or when apis lists no stamp on its versions."""

    content_version: str
    base_content_version: str | None
    rendering: VersionRendering
    groupby: Mapping[str, Any] | None
    without_party_totals: bool = False
    enrichment_stamp: str | None = None


@dataclass(frozen=True)
class RenderingName:
    """The row dfo-apis keeps naming a frame pair `{spec_id, frame_version}`, written when
    a mint listed the file the frame is read from (`read_rendering_name`), answered only
    while that file is still the servable file its dataset version links.

    `content_version` is the dataset version the file is linked under. `rendering` holds
    the members the name was computed from: `columns`, `groupby` and a true
    `without_party_totals`, each absent when unset. `artifact_digest` and
    `enrichment_stamp` are the ones the name holds. `artifact_rendering` is the whole
    rendering the version store records for the link of that file, an incomplete
    rendering's `metadata` marker included. A version's own pair names no file, so its
    `rendering` is empty and the other three are `None`."""

    spec_id: str
    frame_version: str
    content_version: str
    rendering: Mapping[str, Any]
    artifact_digest: str | None
    enrichment_stamp: str | None
    artifact_rendering: Mapping[str, Any] | None


@dataclass(frozen=True)
class Current:
    """The head stands and `frame` is the named frame's rendering of it."""

    frame: FramePair


@dataclass(frozen=True)
class Moved:
    """The named frame is stale, and `frame` is the current frame of the same rendering."""

    frame: FramePair


@dataclass(frozen=True)
class Pending:
    """A rebuild over the inline budget is queued as `operation_id`."""

    operation_id: str
    retry_after_s: float


type RefreshResult = Current | Moved | Pending


@dataclass(frozen=True)
class ComponentRead:
    """A component revision as apis stores it. `frame_ref` is the stored
    intent's frame, `None` for a revision with no frame. `body` is the answer
    untouched."""

    frame_ref: FramePair | None
    body: dict[str, Any]


@dataclass(frozen=True)
class StatedScopeEntry:
    """One scope option a text states (`StatedScopeReading.entries`): its axis, its
    option and the words of the text it was read from."""

    axis: str
    option_id: str
    words: str


@dataclass(frozen=True)
class StatedScopeReading:
    """What one text states of its scope, as Search's reader reads it
    (`read_stated_scopes`).

    `entries` hold one option per axis the text states one option on. `total` says the
    text asks for a total. `sums_providers` says its provider entry sums the bilateral
    and multilateral lines naming no imputed share ("bilateral plus multilateral"),
    which a dataset reads as its own summing option (`provider:contributions` on DAC1).
    `mentions` are the provider options the text names, in order of first mention,
    both options of a text naming two, which therefore has no provider entry,
    included. `named_years` are the calendar years the text names, ascending.
    `projection` says the text asks about the future or about projections. A
    reading from an apis that predates both fields has `()` and `False`."""

    entries: tuple[StatedScopeEntry, ...]
    total: bool
    sums_providers: bool
    mentions: tuple[str, ...]
    named_years: tuple[int, ...] = ()
    projection: bool = False


@dataclass
class RenderDataStream:
    """An open render data response. `chunks` is single use and ends with the
    `stream_render_data` block."""

    content_type: str | None
    content_disposition: str | None
    content_length: int | None
    chunks: AsyncIterator[bytes]


async def _default_sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)
